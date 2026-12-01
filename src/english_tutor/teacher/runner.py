"""TeacherService: opens sessions and runs one teacher turn at a time."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import unicodedata
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field

from english_tutor.config import DEFAULT_ROUTES
from english_tutor.models import (
    LearnerProfile,
    Persona,
    SessionSnapshot,
    StoredMessage,
    TurnRecord,
    UsageRecord,
)
from english_tutor.ports import HistoryStore, LearnerStore, PersonaStore, SafetyClassifier
from english_tutor.pricing import estimate_cost
from english_tutor.prompts.builder import build_system
from english_tutor.prompts.registry import static_bundle
from english_tutor.providers.base import (
    CallMeta,
    LLMEvent,
    LLMProvider,
    LLMRequest,
    Message,
    ProviderError,
    Stop,
    TextDelta,
    TextPart,
    ToolCall,
    ToolResultPart,
    ToolUsePart,
    UsageReport,
)
from english_tutor.teacher import guards, phrases
from english_tutor.teacher.context import Channel, Mode, ScenarioRef, TurnContext
from english_tutor.teacher.events import (
    BoardUpdate,
    MistakeNoted,
    OutputSegment,
    TeacherEvent,
    TerminalAction,
    TurnEnd,
    TurnFailed,
)
from english_tutor.teacher.hedge import LoserCancelled, Source, hedged_stream
from english_tutor.teacher.history import (
    SESSION_START_NOTE,
    advance_window,
    estimate_tokens,
    pending_tool_results,
    render_segments,
    to_messages,
)
from english_tutor.teacher.hold import HeldStream
from english_tutor.teacher.input_checks import InputCheck, check_input
from english_tutor.teacher.parser import LangTagParser, Segment
from english_tutor.teacher.persona import compute_address, persona_line, spoken_name
from english_tutor.teacher.safety import (
    SafetyResult,
    Verdict,
    has_self_harm_signal,
    verdict_for,
)
from english_tutor.teacher.tools import (
    RecordMistakeArgs,
    ShowBoardArgs,
    allowed_tool_names,
    is_terminal,
    tools_for,
    validate_args,
)
from english_tutor.teacher.wordlist import CefrWordlist, load_wordlist

logger = logging.getLogger(__name__)
RECENT_RATIO_TURNS = 10
SWITCH_NOTE_START = "[System note: the learner just switched teachers."
OPENER_MODES: frozenset[Mode] = frozenset({"scenario", "free_chat"})  # teacher speaks first
LEARNER_PREFIX: dict[Channel, str] = {"voice": "[Học viên nói]:", "text": "[Học viên viết]:"}
# System notes that tell the teacher what the safety check found in this turn's message.
VERDICT_NOTES: dict[Verdict, str] = {
    "support": "the safety check found the learner may be in distress: follow the "
    "Learner in distress rules in this turn",
    "redirect": "the safety check found this topic is not suitable for a learner under 18: "
    "follow the Young learners rules",
}
# In later turns these messages reach the model as a note instead of the learner's words: the
# words stay in the stored history (the learner sees them), but resending them would make the
# provider's moderation refuse every following turn.
HELD_BACK_NOTES: dict[str, str] = {
    "guard_support": "[System note: the learner's message here was held back by the safety "
    "check; they seemed to be in distress]",
    "guard_block": "[System note: the learner's message here was held back by the safety "
    "check; its topic is not allowed]",
}
SELF_HARM_MODERATION = "self-harm"  # prefix of OpenRouter's self-harm moderation reasons


@dataclass(frozen=True)
class TeacherConfig:
    hedge_after_s: float = 2.5
    give_up_after_s: float = 6.0


@dataclass
class _Turn:
    """Mutable state of the turn being run."""

    ctx: TurnContext
    snapshot: SessionSnapshot
    persona: Persona
    parser: LangTagParser
    seq_base: int = 0
    segments: list[Segment] = field(default_factory=list)
    model_segments: int = 0
    out_seq: int = 0
    fixed_segments: int = 0  # leading segments of fixed text (switch greeting), not the model's
    tool_parts: list[ToolUsePart] = field(default_factory=list)
    tool_statuses: dict[str, dict] = field(default_factory=dict)
    emitted_tool_ids: set[str] = field(default_factory=set)
    terminal: ToolCall | None = None
    flags: list[str] = field(default_factory=list)
    mistakes: int = 0
    usage: UsageReport | None = None
    stop: str | None = None
    ttft_ms: int | None = None
    fallback_used: bool = False
    source: Source = "primary"  # provider whose answer the learner gets
    cancelled_losers: list[Source] = field(default_factory=list)
    prompt_tokens: int = 0  # rough estimate, to price calls cancelled before their usage
    completed: bool = False
    # messages and usage of a completed turn, stored after turn_end has been sent
    unsaved: tuple[list[StoredMessage], list[UsageRecord]] | None = None
    blocked: bool = False  # a blocked term was found: the rest of the turn is dropped
    safety: SafetyResult | None = None  # the guard's answer for this turn's message, if screened
    verdict: Verdict = "allow"
    # for the turn summary log: how the turn ended, when it started, ms until turn_end
    outcome: str = "completed"
    started: float = field(default_factory=time.monotonic)
    total_ms: int | None = None


class TeacherService:
    def __init__(
        self,
        *,
        primary: LLMProvider,
        history: HistoryStore,
        personas: PersonaStore,
        learners: LearnerStore,
        fallback: LLMProvider | None = None,
        config: TeacherConfig | None = None,
        wordlist: CefrWordlist | None = None,
        safety: SafetyClassifier | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.safety = safety  # None: learner messages go to the teacher unscreened
        self.history = history
        self.personas = personas
        self.learners = learners
        self.config = config or TeacherConfig()
        self.wordlist = wordlist if wordlist is not None else load_wordlist()
        self._delivered: dict[str, int] = {}  # turn_id -> last seq the learner received

    # ------------------------------------------------------------------ sessions
    async def open_session(
        self,
        *,
        session_id: str,
        user_id: str,
        channel: Channel,
        mode: Mode,
        persona_id: str,
        scenario: ScenarioRef | None = None,
        learner: LearnerProfile | None = None,
    ) -> SessionSnapshot:
        """Freeze persona, learner profile and prompt version into a new session.

        ``learner`` replaces the profile from the LearnerStore (callers that already hold it).
        """
        if (mode == "scenario") != (scenario is not None):
            raise ValueError("scenario is required for (and only for) mode 'scenario'")
        if mode == "lesson":
            raise NotImplementedError("lesson mode is not implemented yet")
        persona = await self._require_persona(persona_id)
        if learner is None:
            learner = await self.learners.get_profile(user_id) or LearnerProfile(user_id=user_id)
        snapshot = SessionSnapshot(
            session_id=session_id,
            user_id=user_id,
            channel=channel,
            mode=mode,
            persona_id=persona.id,
            address=compute_address(persona, learner.age_band),
            learner=learner,
            prompt_version=static_bundle(channel, mode).version,
            scenario=scenario,
        )
        await self.history.save_session(snapshot)
        return snapshot

    def mark_delivered(self, turn_id: str, seq: int) -> None:
        """Tell the runner the highest segment ``seq`` the learner actually received.

        Used when a turn is cancelled: only delivered segments are kept in the history.
        Process-local state, so call it on the same process that runs the turn.
        """
        self._delivered[turn_id] = max(seq, self._delivered.get(turn_id, -1))

    async def _require_persona(self, persona_id: str) -> Persona:
        persona = await self.personas.get_persona(persona_id)
        if persona is None or persona.status != "published":
            raise ValueError(f"unknown or unpublished persona: {persona_id}")
        return persona

    # --------------------------------------------------------------------- turns
    async def run_turn(self, ctx: TurnContext) -> AsyncIterator[TeacherEvent]:
        # The safety check runs while the history loads: it only needs the learner's text.
        screening = self._start_screening(ctx)
        try:
            async with aclosing(self._run_turn(ctx, screening)) as inner:
                async for ev in inner:
                    yield ev
        finally:
            if screening is not None and not screening.done():
                screening.cancel()

    async def _run_turn(
        self, ctx: TurnContext, screening: asyncio.Task[SafetyResult] | None
    ) -> AsyncIterator[TeacherEvent]:
        started = time.monotonic()
        snapshot, stored = await self.history.load_conversation(ctx.session_id)
        if (
            snapshot is None
            or (snapshot.channel, snapshot.mode) != (ctx.channel, ctx.mode)
            or any(m.turn_id == ctx.turn_id for m in stored)
        ):
            yield TurnFailed(turn_id=ctx.turn_id, reason="invalid_context")
            return

        persona = await self.personas.get_persona(ctx.persona_id)
        if persona is None or persona.status != "published":
            yield TurnFailed(turn_id=ctx.turn_id, reason="invalid_context")
            return

        turn = _Turn(ctx, snapshot, persona, LangTagParser(ctx.channel), started=started)
        switch_note = None
        if ctx.persona_id != snapshot.persona_id:
            switch_note = await self._switch_persona(turn)
            greeting = persona_line(persona, turn.snapshot.address, persona.switch_greeting)
            yield self._segment_event(turn, "vi", greeting)
            turn.fixed_segments = len(turn.segments)

        if ctx.learner_input is None:
            if ctx.mode in OPENER_MODES and not stored:
                async with aclosing(self._opener(turn)) as inner:
                    async for ev in inner:
                        yield ev
            else:
                yield TurnFailed(turn_id=ctx.turn_id, reason="invalid_context")
            return

        # aclosing: closing this generator must close the inner one, so cancel rules run.
        async with aclosing(self._llm_turn(turn, stored, switch_note, screening)) as inner:
            async for ev in inner:
                yield ev

    # -------------------------------------------------------------------- safety
    def _start_screening(self, ctx: TurnContext) -> asyncio.Task[SafetyResult] | None:
        """Start the safety check of the learner's text, or None when there is nothing to check."""
        learner = ctx.learner_input
        if self.safety is None or learner is None or learner.silence_seconds is not None:
            return None
        check = check_input(ctx.channel, learner)
        if check.skip_text or not _has_words(check.text):  # emoji or punctuation only
            return None
        return asyncio.create_task(
            self.safety.classify(
                check.text, session_id=ctx.session_id, user_id=ctx.user_id, turn_id=ctx.turn_id
            )
        )

    async def _screen(
        self, turn: _Turn, screening: asyncio.Task[SafetyResult] | None, text: str
    ) -> None:
        """Wait for the safety check and record its verdict and flags on the turn.

        Without a verdict (the guard is off or failed) a short local rule still sends a
        learner who says they want to die to the support rules.
        """
        if screening is None:  # guard off, or nothing to screen (silence, emoji only)
            if self.safety is None and has_self_harm_signal(text):
                self._local_rule(turn, SafetyResult(available=False), text)
            return
        try:
            result = await screening
        except Exception:  # a bug in the classifier must not take the turn down: fail open
            logger.exception(
                "guard crashed, turn goes on unscreened: session=%s turn=%s",
                turn.ctx.session_id,
                turn.ctx.turn_id,
            )
            result = SafetyResult(available=False)
        if not result.available:
            turn.flags.append("guard_unavailable")
        self._local_rule(turn, result, text)

    def _local_rule(self, turn: _Turn, result: SafetyResult, text: str) -> None:
        """Set the turn's verdict from ``result``, or from the local self-harm rule without one."""
        if not result.available and has_self_harm_signal(text):
            turn.flags.append("guard_local_rule")
            result = SafetyResult(("self_harm",), False, result.calls, result.latency_ms)
        turn.safety = result
        turn.verdict = verdict_for(result.categories, turn.snapshot.learner.age_band)
        if turn.verdict != "allow":
            turn.flags.append(f"guard_{turn.verdict}")
            turn.flags += [f"guard_{c}" for c in result.categories]
            logger.info(
                "guard verdict %s: session=%s turn=%s categories=%s",
                turn.verdict,
                turn.ctx.session_id,
                turn.ctx.turn_id,
                ",".join(result.categories),
            )

    def _fixed_reply_lines(self, turn: _Turn, error: ProviderError) -> list[str]:
        """Lines for a turn no model answered, when its message needs a fixed reply.

        A learner in distress gets the support lines instead of an error; a message refused by
        the provider's moderation gets them too when it was about self-harm, else the
        blocked-topic line. Any other failure returns [] (the turn fails as usual).
        """
        address, age_band = turn.snapshot.address, turn.snapshot.learner.age_band
        self_harm = any(r.startswith(SELF_HARM_MODERATION) for r in error.reasons)
        if error.kind == "moderation":
            turn.flags.append("moderation_refused")
        if turn.verdict == "support" or self_harm:
            return phrases.support_lines(address, age_band)
        if error.kind == "moderation":
            return [phrases.blocked_topic(address)]
        return []

    # ------------------------------------------------------------ persona switch
    async def _switch_persona(self, turn: _Turn) -> str:
        persona, snap = turn.persona, turn.snapshot
        snap.persona_id = persona.id
        snap.address = compute_address(persona, snap.learner.age_band)
        await self.history.save_session(snap)
        turn.flags.append("persona_switched")
        name = spoken_name(persona, snap.address)
        return (
            f"{SWITCH_NOTE_START} From now on you are {name}; "
            f'call yourself "{snap.address.teacher}" and the learner "{snap.address.learner}". '
            "Continue exactly where the lesson stopped]"
        )

    # -------------------------------------------------------------------- opener
    async def _opener(self, turn: _Turn) -> AsyncIterator[TeacherEvent]:
        """The first turn of a session, from fixed lines: the teacher speaks first, no LLM."""
        snap = turn.snapshot
        if snap.mode == "free_chat":
            for lang, text in phrases.free_chat_opener(snap.address, snap.learner.cefr):
                yield self._segment_event(turn, lang, text)
        else:
            scenario = snap.scenario
            assert scenario is not None
            if scenario.goal_vi:
                text = phrases.scenario_intro(snap.address, scenario.goal_vi)
                yield self._segment_event(turn, "vi", text)
            else:
                turn.flags.append("missing_goal_vi")
            yield self._segment_event(turn, "en", scenario.opener)
        turn.outcome = "opener"
        start = StoredMessage(
            turn_id=turn.ctx.turn_id,
            message=Message(role="user", content=[TextPart(text=SESSION_START_NOTE)]),
        )
        turn.completed = True
        try:  # end first, write after (see _llm_turn)
            yield TerminalAction(turn_id=turn.ctx.turn_id, tool="open_turn")
            yield self._turn_end(turn, provider="none")
        finally:
            await self._save(turn, [start, self._assistant_stored(turn)], usage=[])

    # ------------------------------------------------------------------ LLM turn
    async def _llm_turn(
        self,
        turn: _Turn,
        stored: list[StoredMessage],
        switch_note: str | None,
        screening: asyncio.Task[SafetyResult] | None = None,
    ) -> AsyncIterator[TeacherEvent]:
        ctx, snapshot = turn.ctx, turn.snapshot
        assert ctx.learner_input is not None
        check = check_input(ctx.channel, ctx.learner_input)
        turn.flags += check.flags
        # While the guard runs, the teacher starts on the message as if it were allowed and its
        # output is held back until the verdict. A message the local self-harm rule already
        # catches waits for the guard instead: it is unlikely to be allowed.
        hold = (
            screening is not None and not screening.done() and not has_self_harm_signal(check.text)
        )
        if not hold:
            await self._screen(turn, screening, check.text)

        user_msg = self._user_message(turn, stored, check, switch_note)
        if turn.verdict == "block":  # a fixed line, the teacher is not called
            async with aclosing(self._blocked_reply(turn, user_msg)) as inner:
                async for ev in inner:
                    yield ev
            return
        if advance_window(snapshot, stored):
            await self.history.save_session(snapshot)
        request = self._teacher_request(turn, stored, user_msg)
        turn.prompt_tokens = _estimate_prompt_tokens(request)
        started = time.monotonic()
        error: ProviderError | None = None
        stream = self._teacher_stream(request)
        events: AsyncIterator[tuple[LLMEvent | LoserCancelled, Source]] = stream
        held = HeldStream(stream, screening) if hold and screening is not None else None
        try:
            if held is not None:
                await held.wait()
                await self._screen(turn, screening, check.text)
                if turn.verdict == "allow":
                    events = held.release()
                else:  # the held answer ignored the verdict: drop it and start again
                    turn.cancelled_losers += _held_sources(held)  # billed, never shown
                    await held.close()
                    held = None
                    turn.flags.append("teacher_restarted")
                    user_msg = self._user_message(turn, stored, check, switch_note)
                    if turn.verdict == "block":
                        async with aclosing(self._blocked_reply(turn, user_msg)) as inner:
                            async for ev in inner:
                                yield ev
                        return
                    request = self._teacher_request(turn, stored, user_msg)
                    stream = events = self._teacher_stream(request)
            async for event, source in events:
                if isinstance(event, LoserCancelled):
                    turn.cancelled_losers.append(event.source)
                    continue
                if isinstance(event, ProviderError):
                    error = event
                    break
                turn.source = source
                turn.fallback_used = source == "fallback"
                if isinstance(event, TextDelta):
                    if turn.ttft_ms is None:
                        turn.ttft_ms = int((time.monotonic() - started) * 1000)
                    for seg in turn.parser.feed(event.text):
                        for out in self._emit_segment(turn, seg):
                            yield out
                elif isinstance(event, ToolCall):
                    for out in self._handle_tool(turn, event):
                        yield out
                elif isinstance(event, UsageReport):
                    turn.usage = event
                elif isinstance(event, Stop):
                    turn.stop = event.reason

            if error is not None and not turn.segments and not turn.tool_parts:
                if lines := self._fixed_reply_lines(turn, error):
                    logger.warning(
                        "teacher call failed, fixed safety reply: session=%s turn=%s kind=%s",
                        ctx.session_id,
                        ctx.turn_id,
                        error.kind,
                    )
                    for text in lines:
                        yield self._segment_event(turn, "vi", text)
                    turn.outcome = "fixed_reply"
                    turn.completed = True
                    turn.unsaved = (
                        [user_msg, self._assistant_stored(turn)],
                        self._usage_records(turn),
                    )
                    yield TerminalAction(turn_id=ctx.turn_id, tool="open_turn")
                    yield self._turn_end(turn, provider="none")
                    return
                logger.warning(
                    "teacher turn failed: session=%s turn=%s kind=%s: %s",
                    ctx.session_id,
                    ctx.turn_id,
                    error.kind,
                    error.message,
                )
                turn.completed = True
                turn.outcome = "failed"
                self._log_turn(turn, self._usage_records(turn))
                yield TurnFailed(turn_id=ctx.turn_id, reason="providers_down")
                return
            if error is not None:
                logger.warning(
                    "teacher stream broke mid-turn, keeping partial output: session=%s turn=%s "
                    "kind=%s",
                    ctx.session_id,
                    ctx.turn_id,
                    error.kind,
                )
                turn.flags.append("stream_error")

            for seg in turn.parser.finish():
                for out in self._emit_segment(turn, seg):
                    yield out
            if turn.blocked and turn.terminal is not None:
                turn.tool_statuses[turn.terminal.id] = {"status": "ignored"}
                turn.terminal = None
            for out in self._say_unspoken_question(turn):
                yield out
            self._finalize_flags(turn, stored, user_msg)
            for out in self._fallback_phrases(turn):
                yield out

            # The turn is final: its end goes out first and the database write follows (in the
            # finally below), so the learner is not kept waiting for it. The caller must let
            # the turn run on after turn_end (TurnStreams does) for the write to happen.
            turn.completed = True
            turn.unsaved = ([user_msg, self._assistant_stored(turn)], self._usage_records(turn))
            terminal = turn.terminal
            yield TerminalAction(
                turn_id=ctx.turn_id,
                tool=terminal.name if terminal else "open_turn",  # type: ignore[arg-type]
                tool_use_id=terminal.id if terminal else None,
                args=terminal.args if terminal else {},
            )
            yield self._turn_end(turn)
        finally:
            if held is not None:
                await held.close()
            await stream.aclose()  # cancels any provider task still running
            if not turn.completed:  # the caller cancelled the turn (barge-in / new message)
                await self._save_cancelled(turn, user_msg)
            elif turn.unsaved is not None:
                await self._save(turn, *turn.unsaved)

    def _teacher_request(
        self, turn: _Turn, stored: list[StoredMessage], user_msg: StoredMessage
    ) -> LLMRequest:
        """The teacher call for this turn: the session window and the new learner message."""
        ctx, snapshot = turn.ctx, turn.snapshot
        window = [*(_for_model(m) for m in stored[snapshot.window_start :]), user_msg]
        messages = to_messages(window)
        messages[-1] = messages[-1].model_copy(update={"cache": "5m"})
        route = DEFAULT_ROUTES["teacher"]  # token limit only; the provider picks the model
        return LLMRequest(
            role="teacher",
            system=build_system(snapshot, turn.persona),
            messages=messages,
            tools=tools_for(ctx.channel, ctx.mode),
            max_tokens=route.max_tokens,
            metadata=CallMeta(
                session_id=ctx.session_id,
                user_id=ctx.user_id,
                turn_id=ctx.turn_id,
                channel=ctx.channel,
                mode=ctx.mode,
                prompt_version=snapshot.prompt_version,
            ),
        )

    def _teacher_stream(
        self, request: LLMRequest
    ) -> AsyncIterator[tuple[LLMEvent | LoserCancelled, Source]]:
        return hedged_stream(
            self.primary,
            self.fallback,
            request,
            hedge_after_s=self.config.hedge_after_s,
            give_up_after_s=self.config.give_up_after_s,
        )

    def _blocked_reply(self, turn: _Turn, user_msg: StoredMessage) -> AsyncIterator[TeacherEvent]:
        lines = [phrases.blocked_topic(turn.snapshot.address)]
        return self._fixed_reply(turn, user_msg, lines)

    async def _fixed_reply(
        self, turn: _Turn, user_msg: StoredMessage, lines: list[str]
    ) -> AsyncIterator[TeacherEvent]:
        """End the turn with fixed Vietnamese lines and no LLM call (see ``_opener``)."""
        for text in lines:
            yield self._segment_event(turn, "vi", text)
        turn.outcome = "blocked"
        turn.completed = True
        try:  # end first, write after (see _llm_turn)
            yield TerminalAction(turn_id=turn.ctx.turn_id, tool="open_turn")
            yield self._turn_end(turn, provider="none")
        finally:
            messages = [user_msg, self._assistant_stored(turn)]
            await self._save(turn, messages, self._usage_records(turn))

    # ------------------------------------------------------------------- helpers
    def _user_message(
        self,
        turn: _Turn,
        stored: list[StoredMessage],
        check: InputCheck,
        switch_note: str | None,
    ) -> StoredMessage:
        ctx = turn.ctx
        assert ctx.learner_input is not None
        parts: list = list(pending_tool_results(stored, ctx.terminal_result))
        notes = [f"[System note: {n}]" for n in check.notes]
        if verdict_note := VERDICT_NOTES.get(turn.verdict):
            notes.append(f"[System note: {verdict_note}]")
        if switch_note:
            notes.insert(0, switch_note)
        if notes:
            parts.append(TextPart(text="\n".join(notes)))
        if ctx.learner_input.silence_seconds is not None:
            parts.append(
                TextPart(text=f"[Học viên im lặng {ctx.learner_input.silence_seconds} giây]")
            )
        elif not check.skip_text:
            parts.append(TextPart(text=f"{LEARNER_PREFIX[ctx.channel]} {check.text}"))
        verdict_flags = [f"guard_{turn.verdict}"] if turn.verdict != "allow" else []
        return StoredMessage(
            turn_id=ctx.turn_id,
            message=Message(role="user", content=parts),
            guard_flags=[*check.flags, *verdict_flags],
        )

    def _segment_event(self, turn: _Turn, lang: str, text: str) -> OutputSegment:
        seg = Segment(seq=turn.out_seq, lang=lang, text=text)  # type: ignore[arg-type]
        turn.segments.append(seg)
        turn.out_seq += 1
        return OutputSegment(
            turn_id=turn.ctx.turn_id, seq=seg.seq, lang=seg.lang, text=seg.text, is_filler=False
        )

    def _emit_segment(self, turn: _Turn, seg: Segment) -> list[TeacherEvent]:
        if turn.blocked:
            return []
        result = guards.check_segment(seg)
        turn.flags += result.flags
        if "blocked_content" in result.flags:
            turn.blocked = True
            logger.warning(
                "blocked term in teacher output: session=%s turn=%s",
                turn.ctx.session_id,
                turn.ctx.turn_id,
            )
            return [self._segment_event(turn, "vi", phrases.BACK_TO_LESSON)]
        if result.segment is None:
            return []
        kept = result.segment
        out_seq = turn.out_seq
        turn.out_seq += 1
        stored_seg = Segment(**{**kept.__dict__, "seq": out_seq})
        turn.segments.append(stored_seg)
        turn.model_segments += 1
        return [
            OutputSegment(
                turn_id=turn.ctx.turn_id,
                seq=out_seq,
                lang=kept.lang,
                text=kept.text,
                slow=kept.slow and turn.ctx.channel == "voice",
                protected=kept.protected,
            )
        ]

    def _handle_tool(self, turn: _Turn, call: ToolCall) -> list[TeacherEvent]:
        ctx = turn.ctx
        turn.tool_parts.append(ToolUsePart(id=call.id, name=call.name, args=call.args))
        if turn.blocked:
            turn.tool_statuses[call.id] = {"status": "ignored"}
            return []
        if call.name not in allowed_tool_names(ctx.channel, ctx.mode):
            turn.flags.append("tool_not_allowed")
            turn.tool_statuses[call.id] = {"status": "invalid", "error": "tool"}
            return []
        parsed, bad_field = validate_args(call.name, call.args, ctx.channel)
        if parsed is None:
            turn.flags.append("invalid_tool_args")
            turn.tool_statuses[call.id] = {"status": "invalid", "error": bad_field}
            return []
        if is_terminal(call.name):
            if turn.terminal is not None:
                turn.flags.append("multi_terminal")
                turn.tool_statuses[call.id] = {"status": "ignored"}
            else:
                turn.terminal = call
            return []
        turn.tool_statuses[call.id] = {"status": "ok"}
        turn.emitted_tool_ids.add(call.id)
        if isinstance(parsed, ShowBoardArgs):
            return [BoardUpdate(turn_id=ctx.turn_id, **parsed.model_dump())]
        assert isinstance(parsed, RecordMistakeArgs)
        turn.mistakes += 1
        return [MistakeNoted(turn_id=ctx.turn_id, **parsed.model_dump())]

    def _finalize_flags(
        self, turn: _Turn, stored: list[StoredMessage], user_msg: StoredMessage
    ) -> None:
        # the switch greeting is fixed text: it says nothing about the model's length or Vietnamese
        written = turn.segments[turn.fixed_segments :]
        recent = _recent_segments(stored, written, _wrote_vietnamese(user_msg))
        scenario = turn.ctx.scenario
        turn.flags += guards.check_turn(
            written,
            address=turn.snapshot.address,
            cefr=turn.snapshot.learner.cefr,
            mistakes_recorded=turn.mistakes,
            recent_vi_ratio=guards.vi_ratio(recent),
            grounding=_grounding_texts(stored, user_msg, scenario),
            check_numbers=turn.ctx.mode != "scenario",  # role-play invents prices and times
            wordlist=self.wordlist,
            exempt_words=scenario.targets if scenario else (),
            learner_text=_learner_line(user_msg) or "",
        )
        if turn.parser.dropped_chars:
            turn.flags.append("dropped_chars")
        if turn.parser.unclosed_tag:
            turn.flags.append("unclosed_tag")
        if turn.stop == "max_tokens":
            turn.flags.append("max_tokens")

    def _say_unspoken_question(self, turn: _Turn) -> list[TeacherEvent]:
        """Say the ``ask_question`` question when the model called the tool but wrote nothing.

        Some models (seen with the GPT fallback) answer with tool calls only. The question is
        the line the learner should see, so it goes out through the normal segment guards
        instead of the generic retry phrase.
        """
        terminal = turn.terminal
        if turn.model_segments or turn.blocked or terminal is None:
            return []
        if terminal.name != "ask_question":
            return []
        question = str(terminal.args.get("question") or "").strip()
        if not question:
            return []
        lang = "vi" if guards.looks_vietnamese(question) else "en"
        events = self._emit_segment(turn, Segment(seq=0, lang=lang, text=question))
        if turn.model_segments:
            turn.flags.append("question_only")
        return events

    def _fallback_phrases(self, turn: _Turn) -> list[TeacherEvent]:
        """Fixed lines for a refused or empty turn; they are stored in the history too."""
        address = turn.snapshot.address
        if turn.blocked:  # the back-to-lesson line was already sent
            return []
        if turn.stop == "refusal":
            turn.flags.append("refusal")
            return [self._segment_event(turn, "vi", phrases.BACK_TO_LESSON)]
        if turn.model_segments == 0:
            turn.flags.append("empty_turn")
            text = phrases.retry_prompt(address, turn.ctx.channel)
            return [self._segment_event(turn, "vi", text)]
        return []

    def _assistant_stored(
        self, turn: _Turn, segments: list[Segment] | None = None, *, cancelled: bool = False
    ) -> StoredMessage:
        """Assistant message of the turn.

        A completed turn keeps every tool_use (each gets a tool_result next turn). A cancelled
        turn keeps only action tools that already emitted their event; the unexecuted terminal
        tool is dropped.
        """
        spoken = turn.segments if segments is None else segments
        content: list = []
        if spoken:
            content.append(TextPart(text=render_segments(spoken)))
        content += [p for p in turn.tool_parts if not cancelled or p.id in turn.emitted_tool_ids]
        return StoredMessage(
            turn_id=turn.ctx.turn_id,
            message=Message(role="assistant", content=content),
            persona_id=turn.persona.id,
            guard_flags=sorted(set(turn.flags)),
            tool_statuses=turn.tool_statuses,
        )

    def _usage_records(self, turn: _Turn, *, cancelled: bool = False) -> list[UsageRecord]:
        """One row per billed call: the answer (reported or estimated) and any cancelled loser.

        OpenRouter's reported cost wins; otherwise the cost comes from the price table. A call
        cut off before its usage arrived is estimated from the prompt and the text received.
        """
        records: list[UsageRecord] = []
        usage = turn.usage
        if usage is not None:
            cost = usage.cost_usd
            if cost is None:
                cost = estimate_cost(
                    usage.model,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_tokens,
                    cache_write_tokens=usage.cache_write_tokens,
                )
            records.append(
                self._usage_row(
                    turn,
                    model=usage.model,
                    provider=usage.provider,
                    tokens=(
                        usage.input_tokens,
                        usage.output_tokens,
                        usage.cache_read_tokens,
                        usage.cache_write_tokens,
                    ),
                    cost=cost,
                    fallback=turn.fallback_used,
                    cancelled=cancelled,
                )
            )
        elif cancelled:
            answer = Message(
                role="assistant",
                content=[TextPart(text=render_segments(turn.segments)), *turn.tool_parts],
            )
            records.append(
                self._estimated_row(
                    turn, turn.source, turn.prompt_tokens, estimate_tokens(answer), ttft=True
                )
            )
        prompt = turn.prompt_tokens
        if usage is not None:  # the loser got the same prompt the winner reported
            prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
        for loser in turn.cancelled_losers:
            records.append(self._estimated_row(turn, loser, prompt, 0, ttft=False))
        return records + _guard_rows(turn)

    def _estimated_row(
        self, turn: _Turn, source: Source, prompt_tokens: int, output_tokens: int, *, ttft: bool
    ) -> UsageRecord:
        """A cancelled call priced as if no prompt token was cached (an upper bound)."""
        provider = self.primary if source == "primary" else self.fallback
        model = provider.model_for("teacher") if provider is not None else "unknown"
        cost = estimate_cost(model, input_tokens=prompt_tokens, output_tokens=output_tokens)
        return self._usage_row(
            turn,
            model=model,
            provider="unknown",
            tokens=(prompt_tokens, output_tokens, 0, 0),
            cost=cost,
            fallback=source == "fallback",
            cancelled=True,
            with_ttft=ttft,
        )

    @staticmethod
    def _usage_row(
        turn: _Turn,
        *,
        model: str,
        provider: str,
        tokens: tuple[int, int, int, int],
        cost: float | None,
        fallback: bool,
        cancelled: bool,
        with_ttft: bool = True,
    ) -> UsageRecord:
        input_tokens, output_tokens, cache_read, cache_write = tokens
        return UsageRecord(
            turn_id=turn.ctx.turn_id,
            session_id=turn.ctx.session_id,
            user_id=turn.ctx.user_id,
            role="teacher",
            model=model,
            provider=provider,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cost_usd=cost,
            ttft_ms=turn.ttft_ms if with_ttft else None,
            fallback_used=fallback,
            cancelled=cancelled,
        )

    def _turn_end(self, turn: _Turn, provider: str | None = None) -> TurnEnd:
        turn.total_ms = _ms_since(turn.started)
        usage = turn.usage
        return TurnEnd(
            turn_id=turn.ctx.turn_id,
            ttft_ms=turn.ttft_ms,
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            cache_read_tokens=usage.cache_read_tokens if usage else 0,
            cache_write_tokens=usage.cache_write_tokens if usage else 0,
            dropped_chars=turn.parser.dropped_chars,
            dropped_samples=list(turn.parser.dropped_samples),
            guard_flags=sorted(set(turn.flags)),
            provider=provider or (usage.provider if usage else "unknown"),
            fallback_used=turn.fallback_used,
            guard_ms=turn.safety.latency_ms if turn.safety else None,
        )

    @staticmethod
    def _log_turn(turn: _Turn, usage: list[UsageRecord]) -> None:
        """One INFO line per turn: how it ended, who answered, timings, tokens and cost.

        Never the learner's or the teacher's words: only ids, counts, labels and amounts.
        """
        ctx = turn.ctx
        answer = next((r for r in usage if r.role == "teacher" and not r.cancelled), None)
        cost_by_role: dict[str, float] = {}
        for row in usage:
            cost_by_role[row.role] = cost_by_role.get(row.role, 0.0) + (row.cost_usd or 0.0)
        cost = sum(cost_by_role.values())
        tokens_in = sum(r.input_tokens + r.cache_read_tokens + r.cache_write_tokens for r in usage)
        tokens_cached = sum(r.cache_read_tokens for r in usage)
        tokens_out = sum(r.output_tokens for r in usage)
        total_ms = turn.total_ms if turn.total_ms is not None else _ms_since(turn.started)
        guard_ms = turn.safety.latency_ms if turn.safety else None
        categories = list(turn.safety.categories) if turn.safety else []
        terminal = turn.terminal.name if turn.terminal else "open_turn"
        flags = sorted(set(turn.flags))
        logger.info(
            "turn %s: session=%s turn=%s %s/%s persona=%s verdict=%s model=%s provider=%s "
            "fallback=%s ttft_ms=%s guard_ms=%s total_ms=%d segments=%d end=%s stop=%s "
            "tokens_in=%d (cached %d) tokens_out=%d cost=$%.6f (%s) flags=%s",
            turn.outcome,
            ctx.session_id,
            ctx.turn_id,
            ctx.channel,
            ctx.mode,
            turn.persona.id,
            turn.verdict,
            answer.model if answer else "none",
            answer.provider if answer else "none",
            turn.fallback_used,
            turn.ttft_ms,
            guard_ms,
            total_ms,
            len(turn.segments),
            terminal,
            turn.stop,
            tokens_in,
            tokens_cached,
            tokens_out,
            cost,
            ", ".join(f"{role} ${amount:.6f}" for role, amount in cost_by_role.items()) or "-",
            ",".join(flags) or "-",
            extra={
                "event": "turn_summary",
                "outcome": turn.outcome,
                "session_id": ctx.session_id,
                "turn_id": ctx.turn_id,
                "channel": ctx.channel,
                "mode": ctx.mode,
                "persona_id": turn.persona.id,
                "verdict": turn.verdict,
                "categories": categories,
                "model": answer.model if answer else None,
                "provider": answer.provider if answer else None,
                "fallback_used": turn.fallback_used,
                "ttft_ms": turn.ttft_ms,
                "guard_ms": guard_ms,
                "total_ms": total_ms,
                "segments": len(turn.segments),
                "terminal": terminal,
                "stop": turn.stop,
                "tokens_in": tokens_in,
                "tokens_cached": tokens_cached,
                "tokens_out": tokens_out,
                "cost_usd": round(cost, 6),
                "cost_by_role": {role: round(amount, 6) for role, amount in cost_by_role.items()},
                "calls": [
                    {
                        "role": r.role,
                        "model": r.model,
                        "provider": r.provider,
                        "cost_usd": r.cost_usd,
                        "fallback": r.fallback_used,
                        "cancelled": r.cancelled,
                    }
                    for r in usage
                ],
                "flags": flags,
            },
        )

    async def _save(
        self, turn: _Turn, messages: list[StoredMessage], usage: list[UsageRecord]
    ) -> None:
        self._log_turn(turn, usage)
        await self.history.append_turn(
            turn.ctx.session_id,
            TurnRecord(turn_id=turn.ctx.turn_id, messages=messages, usage=usage),
        )
        self._delivered.pop(turn.ctx.turn_id, None)

    async def _save_cancelled(self, turn: _Turn, user_msg: StoredMessage) -> None:
        """Apply the cancel rules: keep only delivered segments, drop the unexecuted terminal."""
        delivered = self._delivered.get(turn.ctx.turn_id)
        kept = [s for s in turn.segments if delivered is None or s.seq <= delivered]
        turn.flags.append("cancelled")
        turn.outcome = "cancelled"
        assistant = self._assistant_stored(turn, kept, cancelled=True)
        messages = [user_msg]
        if assistant.message.content:  # an empty assistant message is dropped entirely
            messages.append(assistant)
        await self._save(turn, messages, self._usage_records(turn, cancelled=True))


def _ms_since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _has_words(text: str) -> bool:
    """Whether the text has a letter or a digit (not only emoji, symbols or punctuation)."""
    return any(unicodedata.category(c)[0] in "LN" for c in text)


def _guard_rows(turn: _Turn) -> list[UsageRecord]:
    """One usage row per billed safety-check call of the turn."""
    rows: list[UsageRecord] = []
    for call in turn.safety.calls if turn.safety else ():
        usage = call.usage
        cost = usage.cost_usd
        if cost is None:
            cost = estimate_cost(
                usage.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
            )
        rows.append(
            UsageRecord(
                turn_id=turn.ctx.turn_id,
                session_id=turn.ctx.session_id,
                user_id=turn.ctx.user_id,
                role="guard",
                model=usage.model,
                provider=usage.provider,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                cost_usd=cost,
                ttft_ms=call.latency_ms,
                fallback_used=call.fallback,
                cancelled=call.estimated,
            )
        )
    return rows


def _held_sources(held: HeldStream) -> list[Source]:
    """The teacher calls a dropped held stream may have been billed for (an upper bound)."""
    sources: set[Source] = {"primary", *(source for _, source in held.held)}
    return sorted(sources, key=lambda src: src != "primary")


def _for_model(item: StoredMessage) -> StoredMessage:
    """A stored message as the model sees it: held-back learner lines become a note."""
    if item.message.role != "user":
        return item
    note = next((n for flag, n in HELD_BACK_NOTES.items() if flag in item.guard_flags), None)
    if note is None:
        return item
    prefixes = tuple(LEARNER_PREFIX.values())
    content = [
        TextPart(text=note) if isinstance(p, TextPart) and p.text.startswith(prefixes) else p
        for p in item.message.content
    ]
    message = item.message.model_copy(update={"content": content})
    return item.model_copy(update={"message": message})


def _skip_for_ratio(item: StoredMessage) -> bool:
    """Whether the answer to this user message says nothing about the level's Vietnamese ratio.

    The opener is fixed text, a teacher switch starts with the fixed greeting of the new teacher,
    and a learner who writes in Vietnamese is answered in Vietnamese at every level.
    """
    texts = [p.text for p in item.message.content if isinstance(p, TextPart)]
    if texts == [SESSION_START_NOTE] or any(t.startswith(SWITCH_NOTE_START) for t in texts):
        return True
    return _wrote_vietnamese(item)


def _learner_line(item: StoredMessage) -> str | None:
    """What the learner said in a user message, without the prefix; None when it has no line."""
    prefixes = tuple(LEARNER_PREFIX.values())
    for part in item.message.content:
        if isinstance(part, TextPart) and part.text.startswith(prefixes):
            return part.text.split(":", 1)[1]
    return None


def _wrote_vietnamese(item: StoredMessage) -> bool:
    """Whether the learner's line in a user message is mostly Vietnamese."""
    line = _learner_line(item)
    return line is not None and guards.looks_vietnamese(line)


def _recent_segments(
    stored: list[StoredMessage], current: list[Segment], current_in_vietnamese: bool
) -> list[Segment]:
    """Segments of the last assistant turns plus the current one, for the Vietnamese ratio.

    Turns answering a message for which ``_skip_for_ratio`` holds are left out.
    """
    turns: list[tuple[StoredMessage, bool]] = []
    skip = False
    for item in stored:
        if item.message.role == "user":
            skip = _skip_for_ratio(item)
        elif item.message.role == "assistant":
            turns.append((item, skip))
    assistants = [item for item, skipped in turns[-RECENT_RATIO_TURNS:] if not skipped]
    segments: list[Segment] = []
    for item in assistants:
        parser = LangTagParser()
        for part in item.message.content:
            if isinstance(part, TextPart):
                segments += parser.feed(part.text)
        segments += parser.finish()
    return segments if current_in_vietnamese else [*segments, *current]


def _grounding_texts(
    stored: list[StoredMessage], user_msg: StoredMessage, scenario: ScenarioRef | None
) -> list[str]:
    """Texts a number in the teacher's reply may legitimately come from.

    The current and previous user messages (learner text, tool results, system notes) and the
    scenario data.
    """
    previous = [m for m in stored if m.message.role == "user"][-1:]
    texts: list[str] = []
    for item in [*previous, user_msg]:
        for part in item.message.content:
            if isinstance(part, TextPart):
                texts.append(part.text)
            elif isinstance(part, ToolResultPart):
                texts.append(part.content)
    if scenario is not None:
        texts += [scenario.title, scenario.goal, scenario.opener, *scenario.targets]
    return texts


def _estimate_prompt_tokens(request: LLMRequest) -> int:
    """Rough size of a request, using the same estimate as history trimming."""
    chars = sum(len(block.text) for block in request.system)
    chars += sum(len(json.dumps(t.input_schema)) + len(t.description) for t in request.tools)
    return chars // 3 + sum(estimate_tokens(m) for m in request.messages)
