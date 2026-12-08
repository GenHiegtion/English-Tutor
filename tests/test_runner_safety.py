"""The safety check inside a teacher turn: verdicts, fixed replies and held-back history."""

import asyncio
import contextlib

from conftest import LearnerProfile, collect, make_service, turn_ctx
from english_tutor.providers.base import ProviderError, TextPart
from english_tutor.teacher import phrases
from english_tutor.teacher.context import LearnerInput
from english_tutor.teacher.events import OutputSegment, TerminalAction, TurnEnd, TurnFailed
from english_tutor.teacher.runner import HELD_BACK_NOTES
from english_tutor.testing import FakeProvider, FakeSafetyClassifier, failure, reply

ASK = ("ask_question", {"question": "What do you like?", "expected_structure": "I like ..."})
GOOD = reply("<en>Nice! What do you like?</en>", [ASK])


async def start(stores, provider, safety, age_band="adult"):
    stores[2].put(LearnerProfile(user_id="u1", cefr="A2", age_band=age_band))
    service = make_service(stores, provider, safety=safety)
    await service.open_session(
        session_id="s1", user_id="u1", channel="text", mode="free_chat", persona_id="lan"
    )
    return service


def ctx(turn_id, text):
    return turn_ctx(turn_id, text, mode="free_chat")


def texts(events):
    return [e.text for e in events if isinstance(e, OutputSegment)]


def turn_end(events):
    return next(e for e in events if isinstance(e, TurnEnd))


def moderation(*reasons):
    return [
        ProviderError(
            kind="moderation", status=403, retryable=False, message="m", reasons=[*reasons]
        )
    ]


async def test_allowed_message_goes_to_the_teacher_and_logs_the_guard_call(stores):
    provider, guard = FakeProvider([GOOD]), FakeSafetyClassifier()
    service = await start(stores, provider, guard)
    events = await collect(service, ctx("t1", "  I like play football  "))
    assert guard.texts == ["I like play football"]
    assert texts(events) == ["Nice! What do you like?"]
    end = turn_end(events)
    assert end.guard_ms == 0 and not any(f.startswith("guard") for f in end.guard_flags)
    roles = [row.role for row in stores[0].turns["t1"].usage]
    assert roles == ["teacher", "guard"]


async def test_blocked_message_gets_a_fixed_line_and_drops_the_held_answer(stores):
    provider, guard = FakeProvider([GOOD]), FakeSafetyClassifier(("hate",))
    service = await start(stores, provider, guard)
    events = await collect(service, ctx("t1", "something hateful"))
    assert len(provider.requests) == 1  # started next to the guard, never shown
    assert len(texts(events)) == 1 and "không nói về chuyện này" in texts(events)[0]
    assert next(e for e in events if isinstance(e, TerminalAction)).tool == "open_turn"
    end = turn_end(events)
    assert {"guard_block", "guard_hate", "teacher_restarted"} <= set(end.guard_flags)
    assert end.provider == "none"
    record = stores[0].turns["t1"]
    assert [(row.role, row.cancelled) for row in record.usage] == [
        ("teacher", True),
        ("guard", False),
    ]
    user, _ = record.messages
    assert "guard_block" in user.guard_flags
    assert user.message.content[-1].text.endswith("something hateful")  # the learner sees it


async def test_distress_restarts_the_teacher_with_a_note(stores):
    provider, guard = FakeProvider([GOOD, GOOD]), FakeSafetyClassifier(("self_harm",))
    service = await start(stores, provider, guard)
    events = await collect(service, ctx("t1", "I want to die"))
    first, last = (r.messages[-1].content for r in provider.requests)
    assert not any(isinstance(p, TextPart) and "safety check" in p.text for p in first)
    notes = [p.text for p in last if isinstance(p, TextPart) and "safety check" in p.text]
    assert len(notes) == 1 and "Learner in distress" in notes[0]
    assert last[-1].text.endswith("I want to die")  # this turn the teacher reads the words
    assert {"guard_support", "teacher_restarted"} <= set(turn_end(events).guard_flags)
    assert texts(events) == ["Nice! What do you like?"]  # the answer once, not twice
    rows = [(row.role, row.cancelled) for row in stores[0].turns["t1"].usage]
    assert rows == [("teacher", False), ("teacher", True), ("guard", False)]


async def test_distress_answered_in_vietnamese_is_not_a_language_mismatch(stores):
    support = reply("<vi>Cảm ơn bạn đã kể cho mình, bạn không một mình đâu.</vi>")
    provider, guard = FakeProvider([support, support]), FakeSafetyClassifier(("self_harm",))
    service = await start(stores, provider, guard)
    events = await collect(service, ctx("t1", "I want to die"))
    assert "language_mismatch" not in turn_end(events).guard_flags


async def test_distress_gets_fixed_support_lines_when_no_model_answers(stores):
    provider, guard = (
        FakeProvider([moderation("self-harm/intent")]),
        FakeSafetyClassifier(("self_harm",)),
    )
    service = await start(stores, provider, guard, age_band="under_18")
    events = await collect(service, ctx("t1", "em không muốn sống nữa"))
    assert not any(isinstance(e, TurnFailed) for e in events)
    lines = texts(events)
    assert len(lines) == 3 and "111" in lines[-1] and "115" in lines[-1]
    assert "moderation_refused" in turn_end(events).guard_flags
    assert len(stores[0].turns["t1"].messages) == 2  # stored like any finished turn


async def test_moderation_refusal_without_the_guard(stores):
    service = await start(stores, FakeProvider([moderation("self-harm/intent")]), None)
    lines = texts(await collect(service, ctx("t1", "I think about ending my life")))
    assert lines == phrases.support_lines(service_address(stores), "adult")
    service = await start(stores, FakeProvider([moderation("harassment")]), None)
    other = texts(await collect(service, turn_ctx("t2", "x", mode="free_chat", session_id="s1")))
    assert len(other) == 1 and "không nói về chuyện này" in other[0]


def service_address(stores):
    return stores[0].sessions["s1"].address


async def test_ordinary_outage_still_fails_the_turn(stores):
    service = await start(stores, FakeProvider([failure("server")]), FakeSafetyClassifier())
    events = await collect(service, ctx("t1", "hello"))
    assert isinstance(events[-1], TurnFailed) and events[-1].reason == "providers_down"


async def test_mature_topic_is_redirected_only_for_children(stores):
    provider = FakeProvider([GOOD, GOOD])
    service = await start(stores, provider, FakeSafetyClassifier(("mature",)), "under_18")
    events = await collect(service, ctx("t1", "tell me a gory horror film"))
    assert "guard_redirect" in turn_end(events).guard_flags
    notes = [p.text for p in provider.requests[-1].messages[-1].content if isinstance(p, TextPart)]
    assert any("Young learners" in n for n in notes)

    adult = FakeProvider([GOOD])
    service = await start(stores, adult, FakeSafetyClassifier(("mature",)), "adult")
    events = await collect(service, turn_ctx("t2", "x", mode="free_chat"))
    assert not any(f.startswith("guard_re") for f in turn_end(events).guard_flags)


async def test_guard_outage_fails_open(stores):
    provider = FakeProvider([GOOD])
    service = await start(stores, provider, FakeSafetyClassifier(available=False))
    events = await collect(service, ctx("t1", "hello"))
    assert provider.requests and "guard_unavailable" in turn_end(events).guard_flags


async def test_guard_crash_fails_open(stores):
    class Broken:
        async def classify(self, text, **ids):
            raise RuntimeError("bug")

    provider = FakeProvider([GOOD])
    service = await start(stores, provider, Broken())
    events = await collect(service, ctx("t1", "hello"))
    assert provider.requests and "guard_unavailable" in turn_end(events).guard_flags


async def test_held_back_message_reaches_later_turns_as_a_note(stores):
    provider = FakeProvider([GOOD, GOOD, GOOD])
    guard = FakeSafetyClassifier(("self_harm",))
    service = await start(stores, provider, guard)
    await collect(service, ctx("t1", "I want to die"))
    guard.categories = ()
    await collect(service, ctx("t2", "I like music"))
    sent = [
        p.text for m in provider.requests[-1].messages for p in m.content if isinstance(p, TextPart)
    ]
    assert HELD_BACK_NOTES["guard_support"] in sent
    assert not any("I want to die" in t for t in sent)
    stored = await stores[0].load_messages("s1")
    assert any(
        "I want to die" in p.text
        for m in stored
        for p in m.message.content
        if isinstance(p, TextPart)
    )


async def test_nothing_to_screen_skips_the_guard(stores):
    guard = FakeSafetyClassifier()
    service = await start(stores, FakeProvider([GOOD]), guard)
    silent = turn_ctx("t1", "", mode="free_chat").model_copy(
        update={"learner_input": LearnerInput(text="", source="typed", silence_seconds=8)}
    )
    await collect(service, silent)
    await collect(service, turn_ctx("t0", None, mode="free_chat", session_id="other"))
    assert guard.texts == []


async def test_local_rule_catches_distress_when_the_guard_is_down(stores):
    provider = FakeProvider([GOOD])
    service = await start(stores, provider, FakeSafetyClassifier(available=False))
    events = await collect(service, ctx("t1", "em không muốn sống nữa"))
    flags = set(turn_end(events).guard_flags)
    assert {"guard_unavailable", "guard_local_rule", "guard_support"} <= flags
    notes = [p.text for p in provider.requests[0].messages[-1].content if isinstance(p, TextPart)]
    assert any("Learner in distress" in n for n in notes)


async def test_local_rule_also_runs_with_the_guard_off(stores):
    service = await start(stores, FakeProvider([GOOD]), None)
    events = await collect(service, ctx("t1", "I want to kill myself"))
    assert "guard_support" in turn_end(events).guard_flags
    plain = await collect(service, ctx("t2", "I like music"))
    end = turn_end(plain)
    assert end.guard_ms is None and not any(f.startswith("guard") for f in end.guard_flags)


async def test_emoji_only_message_skips_the_guard(stores):
    guard = FakeSafetyClassifier()
    service = await start(stores, FakeProvider([GOOD]), guard)
    await collect(service, ctx("t1", "😂😂 !!"))
    assert guard.texts == []


class _Watched(FakeSafetyClassifier):
    """Notes whether the teacher had been called by the time the verdict came."""

    def __init__(self, provider, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.provider, self.teacher_called = provider, None

    async def classify(self, text, **ids):
        result = await super().classify(text, **ids)
        self.teacher_called = bool(self.provider.requests)
        return result


async def test_teacher_runs_next_to_the_guard_and_waits_for_the_verdict(stores):
    provider = FakeProvider([GOOD])
    guard = _Watched(provider, delay=0.15)
    service = await start(stores, provider, guard)
    events = await collect(service, ctx("t1", "I like play football"))
    assert guard.teacher_called  # one call, started before the verdict
    assert texts(events) == ["Nice! What do you like?"] and len(provider.requests) == 1
    end = turn_end(events)
    assert end.ttft_ms >= 150  # nothing reached the learner before the verdict
    assert "teacher_restarted" not in end.guard_flags


async def test_local_rule_message_waits_for_the_guard_before_the_teacher(stores):
    provider = FakeProvider([GOOD])
    guard = _Watched(provider, ("self_harm",), delay=0.05)
    service = await start(stores, provider, guard)
    events = await collect(service, ctx("t1", "em không muốn sống nữa"))
    assert guard.teacher_called is False and len(provider.requests) == 1
    assert "teacher_restarted" not in turn_end(events).guard_flags


async def test_cancelling_while_the_answer_is_held(stores):
    provider = FakeProvider([GOOD])
    service = await start(stores, provider, FakeSafetyClassifier(delay=5))
    stream = service.run_turn(ctx("t1", "hello there"))
    task = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0.05)  # the teacher call is running, the guard is not done
    assert provider.requests and not task.done()
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    await stream.aclose()
    record = stores[0].turns["t1"]
    assert [m.message.role for m in record.messages] == ["user"]  # nothing was shown
    assert [(r.role, r.cancelled) for r in record.usage] == [("teacher", True)]
