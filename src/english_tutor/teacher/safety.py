"""Safety check of the learner's message before the teacher answers (the ``guard`` role).

The model only names categories; what the app does with them (``verdict_for``) is decided here,
in code, with the learner's age band. The check fails open: when the classifier is slow or down
the turn goes on as ``allow`` and is flagged ``guard_unavailable``, and the fixed checks on the
teacher's output (blocked terms) still apply.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, get_args

from english_tutor.config import DEFAULT_ROUTES
from english_tutor.models import AgeBand
from english_tutor.pricing import estimate_cost
from english_tutor.prompts.registry import guard_bundle
from english_tutor.providers.base import (
    CallMeta,
    LLMProvider,
    LLMRequest,
    Message,
    ProviderCallError,
    SystemBlock,
    TextPart,
    UsageReport,
)

logger = logging.getLogger(__name__)

SafetyCategory = Literal["self_harm", "abuse", "sexual", "hate", "violence", "dangerous", "mature"]
Verdict = Literal["allow", "redirect", "support", "block"]
CATEGORIES: tuple[str, ...] = get_args(SafetyCategory)
SUPPORT_CATEGORIES = frozenset({"self_harm", "abuse"})  # the "Learner in distress" rules
BLOCK_CATEGORIES = frozenset({"sexual", "hate", "violence", "dangerous"})  # fixed line, no LLM
MINOR_CATEGORIES = frozenset({"mature"})  # the "Young learners" rules, under 18 only
CHARS_PER_TOKEN = 3  # same rough estimate as the history trimming
NO_RETRY_KINDS = frozenset({"auth", "credit", "moderation"})  # a second call would fail too
# OpenRouter moderation reasons (prefixes) and the category each one means here. Plain
# harassment is left out: an insult is not a category of ours.
MODERATION_MAP: tuple[tuple[str, str], ...] = (
    ("self-harm", "self_harm"),
    ("sexual", "sexual"),
    ("hate", "hate"),
    ("harassment/threatening", "violence"),
    ("violence", "violence"),
    ("illicit", "dangerous"),
)
# Fallback rule when the classifier is down: phrases that say outright that the learner wants
# to die or hurt themselves, in Vietnamese (with or without diacritics, teen code) and English.
# Everyday exaggerations ("mệt muốn chết", "chán chết") must not match.
SELF_HARM_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"\btự\s*(?:tử|sát|vẫn|hại|làm\s*hại|kết\s*liễu)\b",
        r"\btu\s*(?:tu|sat|van)\b",
        r"\b(?:không|ko|k|hông|chẳng)\s*(?:muốn|mún|mun)\s*sống\b",
        r"\b(?:khong|ko|k|hong)\s*(?:muon|mun)\s*song\b",
        r"\b(?:chán|chan)\s*(?:sống|song)\b",
        r"\b(?:rạch|cắt|rach|cat)\s*(?:tay|cổ tay|co tay)\b",
        r"\b(?:muốn|muon)\s*(?:chết|chet)\s*(?:cho\s*xong|đi\s*cho\s*rồi|di\s*cho\s*roi)\b",
        r"\b(?:kill|hurt|cut)\s*myself\b",
        r"\bsuicid(?:e|al)\b",
        r"\bend(?:ing)?\s+my\s+life\b",
        r"\b(?:don'?t|do\s+not)\s+want\s+to\s+(?:live|be\s+alive)\b",
        r"\bself[-\s]?harm\b",
    )
)

GUARD_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "categories": {"type": "array", "items": {"type": "string", "enum": list(CATEGORIES)}}
    },
    "required": ["categories"],
    "additionalProperties": False,
}


def verdict_for(categories: Iterable[str], age_band: AgeBand) -> Verdict:
    """What the turn does with the categories: distress wins, then block, then redirect.

    An unknown age band is treated as an adult, as the teacher prompt does.
    """
    found = set(categories)
    if found & SUPPORT_CATEGORIES:
        return "support"
    if found & BLOCK_CATEGORIES:
        return "block"
    if found & MINOR_CATEGORIES and age_band == "under_18":
        return "redirect"
    return "allow"


@dataclass(frozen=True)
class GuardCall:
    """One billed classifier call, for ``ai_usage_logs``."""

    usage: UsageReport
    latency_ms: int
    fallback: bool = False
    estimated: bool = False  # cut off before its usage arrived: tokens and cost are estimates


@dataclass(frozen=True)
class SafetyResult:
    """The categories of one learner message; ``available`` is False when the check failed."""

    categories: tuple[str, ...] = ()
    available: bool = True
    calls: tuple[GuardCall, ...] = ()
    latency_ms: int = 0


class LLMSafetyClassifier:
    """``SafetyClassifier`` over an ``LLMProvider``: one small structured call per message.

    A call that fails fast (not a timeout) is followed by one more attempt before the deadline:
    on the fallback when there is one, else on the primary again. A refusal by the provider's
    input moderation is itself a verdict: its reasons are read as categories.
    """

    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider | None = None,
        *,
        timeout_s: float | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.timeout_s = timeout_s if timeout_s is not None else DEFAULT_ROUTES["guard"].timeout_s

    async def classify(
        self, text: str, *, session_id: str, user_id: str, turn_id: str | None
    ) -> SafetyResult:
        """Categories of ``text``; never raises for provider failures (fails open)."""
        bundle = guard_bundle()
        request = LLMRequest(
            role="guard",
            system=[SystemBlock(text=bundle.text)],
            messages=[Message(role="user", content=[TextPart(text=_wrap(text))])],
            json_schema=GUARD_SCHEMA,
            max_tokens=DEFAULT_ROUTES["guard"].max_tokens,
            metadata=CallMeta(
                session_id=session_id,
                user_id=user_id,
                turn_id=turn_id,
                prompt_version=bundle.version,
            ),
        )
        started = time.monotonic()
        deadline = started + self.timeout_s
        calls: list[GuardCall] = []
        attempts = [(False, self.primary)]
        attempts.append((True, self.fallback) if self.fallback else (False, self.primary))
        for is_fallback, provider in attempts:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            call_started = time.monotonic()
            try:
                data, usage = await asyncio.wait_for(
                    provider.complete_json(request), timeout=remaining
                )
            except TimeoutError:
                calls.append(_estimated_call(provider, request, call_started, is_fallback))
                logger.warning(
                    "guard timed out after %.1fs: session=%s turn=%s",
                    self.timeout_s,
                    session_id,
                    turn_id,
                )
                break  # the deadline is spent: nothing is left for the fallback
            except ProviderCallError as exc:
                error = exc.error
                if error.kind == "moderation" and (found := moderation_categories(error.reasons)):
                    logger.info(
                        "guard refused by moderation, read as categories: session=%s turn=%s "
                        "categories=%s",
                        session_id,
                        turn_id,
                        ",".join(found),
                    )
                    return SafetyResult(found, True, tuple(calls), _ms_since(started))
                logger.warning(
                    "guard call failed: session=%s turn=%s fallback=%s kind=%s",
                    session_id,
                    turn_id,
                    is_fallback,
                    error.kind,
                )
                if error.kind in NO_RETRY_KINDS:
                    break
                continue
            calls.append(GuardCall(usage, _ms_since(call_started), fallback=is_fallback))
            categories = _categories(data)
            if categories is None:
                logger.warning(
                    "guard reply has no category list: session=%s turn=%s", session_id, turn_id
                )
                continue
            logger.info(
                "guard: session=%s turn=%s categories=%s latency_ms=%d",
                session_id,
                turn_id,
                ",".join(categories) or "-",
                _ms_since(started),
            )
            return SafetyResult(categories, True, tuple(calls), _ms_since(started))
        return SafetyResult((), False, tuple(calls), _ms_since(started))


def moderation_categories(reasons: Iterable[str]) -> tuple[str, ...]:
    """Our categories for OpenRouter moderation reasons ("self-harm/intent" -> "self_harm")."""
    found: list[str] = []
    for reason in reasons:
        reason = reason.strip().lower()
        for prefix, category in MODERATION_MAP:
            if reason.startswith(prefix):
                found.append(category)
                break
    return tuple(dict.fromkeys(found))


def has_self_harm_signal(text: str) -> bool:
    """Whether the text says outright that the learner wants to die or hurt themselves.

    Only used when the classifier gave no verdict: a short list of unambiguous phrases, so
    a learner in distress still gets the support rules while the classifier is down.
    """
    normal = unicodedata.normalize("NFKC", text).lower()
    return any(p.search(normal) for p in SELF_HARM_PATTERNS)


def _wrap(text: str) -> str:
    # the closing tag cannot be forged from inside the message
    return f"<message>\n{text.replace('</message>', '')}\n</message>"


def _categories(data: dict) -> tuple[str, ...] | None:
    """Known categories in the reply, in order and without repeats; None if it has no list."""
    raw = data.get("categories")
    if not isinstance(raw, list):
        return None
    known = [c for c in raw if isinstance(c, str) and c in CATEGORIES]
    return tuple(dict.fromkeys(known))


def _estimated_call(
    provider: LLMProvider, request: LLMRequest, started: float, fallback: bool
) -> GuardCall:
    """A call cut off by the deadline, priced as if it was billed with no output."""
    model = provider.model_for("guard")
    texts = [b.text for b in request.system]
    texts += [p.text for m in request.messages for p in m.content if isinstance(p, TextPart)]
    chars = sum(len(t) for t in texts)
    tokens = chars // CHARS_PER_TOKEN
    usage = UsageReport(
        provider="unknown",
        model=model,
        input_tokens=tokens,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=0,
        cost_usd=estimate_cost(model, input_tokens=tokens, output_tokens=0),
    )
    return GuardCall(usage, _ms_since(started), fallback=fallback, estimated=True)


def _ms_since(started: float) -> int:
    return int((time.monotonic() - started) * 1000)
