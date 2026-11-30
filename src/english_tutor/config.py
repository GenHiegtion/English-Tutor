"""Model routing configuration per role.

Model ids can be overridden from the environment (``.env``), without code changes:

- ``ENGLISH_TUTOR_<ROLE>_MODEL``: primary model of the role, e.g. ``ENGLISH_TUTOR_TEACHER_MODEL``.
- ``ENGLISH_TUTOR_<ROLE>_FALLBACK_MODEL``: hedged fallback; ``none`` disables it.
- ``ENGLISH_TUTOR_<ROLE>_PROVIDER`` / ``_FALLBACK_PROVIDER``: the OpenRouter provider slug that
  serves that model (e.g. ``anthropic``, ``google-vertex``, ``amazon-bedrock``). Setting a model
  without its provider clears the default provider, so an ``anthropic/`` model goes to Anthropic
  and any other model to whichever provider OpenRouter picks.

Unset or empty variables keep the defaults below. Token limits, effort and timeouts stay in code:
they are tuned together with the prompts.

``ENGLISH_TUTOR_GUARD`` (``on`` by default, or ``off``) turns the safety classifier that screens
every learner message before the teacher answers on or off.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel

Effort = Literal["low", "medium", "high", "xhigh", "max"]
ENV_PREFIX = "ENGLISH_TUTOR_"
DISABLED = "none"
GUARD_ENV = f"{ENV_PREFIX}GUARD"
GUARD_SWITCH = {"on": True, "off": False}


class ConfigError(ValueError):
    """Invalid or missing configuration (environment variables)."""


class ModelRoute(BaseModel):
    model: str
    effort: Effort = "low"
    thinking: Literal["disabled", "adaptive"] = "disabled"
    max_tokens: int = 400
    timeout_s: float = 30.0
    fallback_model: str | None = None
    # OpenRouter provider slug; None = Anthropic for ``anthropic/`` models, else OpenRouter's pick.
    provider: str | None = None
    fallback_provider: str | None = None


# The teacher falls back to the same model through another provider: the prompts and eval results
# carry over, and an outage or slowdown of Anthropic's own API is covered. Vertex serves the same
# parameters as Anthropic on OpenRouter (Bedrock lacks structured outputs).
# Starting values; re-measure with english_tutor.evals.bench_latency.
# Background roles default to Haiku to keep costs low; a stronger model (e.g. Sonnet) can be
# set per role through the environment once the budget allows.
DEFAULT_ROUTES: dict[str, ModelRoute] = {
    "teacher": ModelRoute(
        model="anthropic/claude-haiku-5.5",
        fallback_model="anthropic/claude-haiku-5.5",
        fallback_provider="google-vertex",
        max_tokens=700,
        timeout_s=6.0,
    ),
    # Screens the learner's message while the teacher's answer is held back: one small JSON
    # answer within a short deadline (it fails open). Not an Anthropic endpoint: Anthropic's
    # own moderation refuses the very messages the guard must read. Measured 2026-11-30 on the
    # guard eval ×3, no misses and no false blocks on either provider: Wafer (US) 99% correct,
    # median 0.83 s; Inference.net (US) 97%, 0.85 s. Twice as fast as the cheapest providers
    # (Pearl Research 1.4–1.6 s) for a few thousandths of a dollar more per 1,000 turns.
    "guard": ModelRoute(
        model="deepseek/deepseek-v4.1-flash-1017",
        provider="wafer/us",
        fallback_model="deepseek/deepseek-v4.1-flash-1017",
        fallback_provider="inference-net/us",
        max_tokens=60,
        timeout_s=2.5,
    ),
    "examiner": ModelRoute(
        model="anthropic/claude-haiku-5.5", effort="medium", max_tokens=1500, timeout_s=30.0
    ),
    "reporter": ModelRoute(
        model="anthropic/claude-haiku-5.5", effort="medium", max_tokens=2500, timeout_s=60.0
    ),
    "writer": ModelRoute(
        model="anthropic/claude-haiku-5.5", effort="medium", max_tokens=4000, timeout_s=120.0
    ),
}


def load_routes(environ: Mapping[str, str] | None = None) -> dict[str, ModelRoute]:
    """``DEFAULT_ROUTES`` with model ids overridden by ``ENGLISH_TUTOR_<ROLE>_[FALLBACK_]MODEL``."""
    env = os.environ if environ is None else environ
    routes: dict[str, ModelRoute] = {}
    for role, route in DEFAULT_ROUTES.items():
        update: dict[str, str | None] = {}
        prefix = f"{ENV_PREFIX}{role.upper()}"
        if model := env.get(f"{prefix}_MODEL", "").strip():
            update["model"] = _model_id(f"{prefix}_MODEL", model)
            update["provider"] = None
        if fallback := env.get(f"{prefix}_FALLBACK_MODEL", "").strip():
            disabled = fallback.lower() == DISABLED
            update["fallback_model"] = (
                None if disabled else _model_id(f"{prefix}_FALLBACK_MODEL", fallback)
            )
            update["fallback_provider"] = None
        if provider := env.get(f"{prefix}_PROVIDER", "").strip():
            update["provider"] = _provider_slug(f"{prefix}_PROVIDER", provider)
        if fallback_provider := env.get(f"{prefix}_FALLBACK_PROVIDER", "").strip():
            update["fallback_provider"] = _provider_slug(
                f"{prefix}_FALLBACK_PROVIDER", fallback_provider
            )
        routes[role] = route.model_copy(update=update)
    return routes


def guard_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether learner messages go through the safety classifier (``ENGLISH_TUTOR_GUARD``)."""
    env = os.environ if environ is None else environ
    value = env.get(GUARD_ENV, "").strip().lower() or "on"
    if value not in GUARD_SWITCH:
        raise ConfigError(f"{GUARD_ENV} must be 'on' or 'off', got {value!r}")
    return GUARD_SWITCH[value]


def _model_id(name: str, value: str) -> str:
    vendor, _, model = value.partition("/")
    if not vendor or not model or " " in value:
        raise ConfigError(
            f"{name} must be an OpenRouter model id like 'vendor/model', got {value!r}"
        )
    return value


def _provider_slug(name: str, value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*(/[a-z0-9-]+){0,2}", value):
        raise ConfigError(
            f"{name} must be an OpenRouter provider slug like 'google-vertex', got {value!r}"
        )
    return value
