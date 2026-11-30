"""Test doubles that need no network: a scripted LLM provider and event helpers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable

from english_tutor.providers.base import (
    LLMEvent,
    LLMRequest,
    ProviderCallError,
    ProviderError,
    Stop,
    TextDelta,
    ToolCall,
    UsageReport,
)
from english_tutor.teacher.safety import GuardCall, SafetyResult


def reply(
    text: str = "",
    tools: Iterable[tuple[str, dict]] = (),
    *,
    stop: str | None = None,
    chunk: int = 7,
    cost: float | None = 0.0001,
) -> list[LLMEvent]:
    """Build the events of one model reply: text in small chunks, tools, usage and stop."""
    events: list[LLMEvent] = [
        TextDelta(text=text[i : i + chunk]) for i in range(0, len(text), chunk)
    ]
    calls = [ToolCall(id=f"tu_{i}", name=n, args=a) for i, (n, a) in enumerate(tools)]
    events += calls
    events.append(
        UsageReport(
            provider="fake",
            model="fake/model",
            input_tokens=100,
            output_tokens=20,
            cache_read_tokens=0,
            cache_write_tokens=0,
            cost_usd=cost,
        )
    )
    events.append(Stop(reason=stop or ("tool_use" if calls else "end_turn")))  # type: ignore[arg-type]
    return events


def failure(kind: str = "server") -> list[LLMEvent]:
    return [ProviderError(kind=kind, retryable=True, message="scripted failure")]  # type: ignore[arg-type]


class FakeProvider:
    """Plays scripted replies in order and records every request it receives."""

    def __init__(
        self,
        scripts: list[list[LLMEvent]],
        *,
        first_token_delay: float = 0.0,
        model: str = "fake/model",
    ) -> None:
        self._scripts = list(scripts)
        self.model = model
        self.first_token_delay = first_token_delay
        self.requests: list[LLMRequest] = []
        self.cancelled = 0

    def model_for(self, role: str) -> str:
        return self.model

    async def stream(self, req: LLMRequest) -> AsyncIterator[LLMEvent]:
        self.requests.append(req)
        script = self._scripts.pop(0) if self._scripts else reply("<vi>Ok.</vi>")
        try:
            if self.first_token_delay:
                await asyncio.sleep(self.first_token_delay)
            for event in script:
                yield event
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise

    async def complete_json(self, req: LLMRequest) -> tuple[dict, UsageReport]:
        """Play the next script as one JSON reply: a dict, or an error to raise."""
        self.requests.append(req)
        script = self._scripts.pop(0) if self._scripts else [{}]
        if self.first_token_delay:
            await asyncio.sleep(self.first_token_delay)
        head = script[0]
        if isinstance(head, ProviderError):
            raise ProviderCallError(head)
        return head, _usage()  # type: ignore[return-value]


def _usage(cost: float | None = 0.00002) -> UsageReport:
    return UsageReport(
        provider="fake",
        model="fake/guard",
        input_tokens=300,
        output_tokens=8,
        cache_read_tokens=0,
        cache_write_tokens=0,
        cost_usd=cost,
    )


class FakeSafetyClassifier:
    """A ``SafetyClassifier`` that answers with fixed categories and records the texts."""

    def __init__(
        self, categories: tuple[str, ...] = (), *, available: bool = True, delay: float = 0.0
    ) -> None:
        self.categories = categories
        self.available = available
        self.delay = delay
        self.texts: list[str] = []

    async def classify(
        self, text: str, *, session_id: str, user_id: str, turn_id: str | None
    ) -> SafetyResult:
        """The fixed answer, after ``delay`` seconds."""
        self.texts.append(text)
        if self.delay:
            await asyncio.sleep(self.delay)
        calls = (GuardCall(_usage(), latency_ms=int(self.delay * 1000)),)
        if not self.available:
            return SafetyResult((), available=False, calls=(), latency_ms=0)
        return SafetyResult(self.categories, True, calls, latency_ms=int(self.delay * 1000))
