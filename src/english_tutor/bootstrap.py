"""Wiring helpers that build a TeacherService from environment settings."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator

from dotenv import load_dotenv

from english_tutor.adapters.memory import MemoryHistoryStore, MemoryLearnerStore, MemoryPersonaStore
from english_tutor.config import ConfigError, guard_enabled, load_routes
from english_tutor.ports import HistoryStore, LearnerStore, PersonaStore, SafetyClassifier
from english_tutor.providers.base import LLMEvent, LLMProvider, LLMRequest
from english_tutor.providers.openrouter_provider import API_KEY_ENV, OpenRouterProvider
from english_tutor.teacher.runner import TeacherService
from english_tutor.teacher.safety import LLMSafetyClassifier
from english_tutor.testing import FakeProvider, reply

LOG_LEVEL_ENV = "ENGLISH_TUTOR_LOG_LEVEL"


def configure_logging() -> None:
    """Log to stderr; ``ENGLISH_TUTOR_LOG_LEVEL`` (default WARNING) sets our loggers' level.

    Third-party libraries stay at WARNING. For the CLI and dev server only: a host application
    (the web backend, the voice bot) configures logging itself.
    """
    load_dotenv()
    level = os.environ.get(LOG_LEVEL_ENV, "WARNING").upper()
    if level not in logging.getLevelNamesMapping():
        level = "WARNING"
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("english_tutor").setLevel(level)


def build_service(
    *,
    offline: bool = False,
    learners: LearnerStore | None = None,
    history: HistoryStore | None = None,
    personas: PersonaStore | None = None,
) -> TeacherService:
    """TeacherService over the given stores (in-memory by default).

    ``offline`` swaps OpenRouter for a canned provider and skips the safety check;
    otherwise ``ENGLISH_TUTOR_GUARD`` decides whether learner messages are screened.
    """
    load_dotenv()
    primary: LLMProvider
    fallback: LLMProvider | None
    safety: SafetyClassifier | None = None
    if offline:
        primary = _OfflineProvider()
        fallback = None
    else:
        if not os.environ.get(API_KEY_ENV):
            raise ConfigError(f"{API_KEY_ENV} is not set (put it in .env or use --offline)")
        routes = load_routes()  # after load_dotenv, so .env overrides apply
        openrouter = OpenRouterProvider(routes=routes)
        primary = openrouter
        fallback = openrouter.fallback("teacher")
        if guard_enabled():
            safety = guard_classifier(openrouter)
    return TeacherService(
        primary=primary,
        fallback=fallback,
        safety=safety,
        history=history or MemoryHistoryStore(),
        personas=personas or MemoryPersonaStore.from_seed(),
        learners=learners or MemoryLearnerStore(),
    )


def guard_classifier(openrouter: OpenRouterProvider) -> LLMSafetyClassifier:
    """The safety classifier on the ``guard`` route (model, provider, optional fallback)."""
    route = openrouter.routes["guard"]
    return LLMSafetyClassifier(openrouter, openrouter.fallback("guard"), timeout_s=route.timeout_s)


class _OfflineProvider(FakeProvider):
    """Always answers with a fixed short reply, for trying the plumbing without an API key."""

    def __init__(self) -> None:
        super().__init__([])

    async def stream(self, req: LLMRequest) -> AsyncIterator[LLMEvent]:
        self._scripts = [
            reply(
                "<vi>Đây là câu trả lời mẫu ở chế độ offline.</vi><en>Please try again.</en>",
                [("ask_question", {"question": "Ready?", "expected_structure": "yes/no"})],
            )
        ]
        async for event in super().stream(req):
            yield event
