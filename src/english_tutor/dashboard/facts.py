"""Turns as the dashboard sees them, rebuilt from the stored message and usage rows.

A turn writes its messages and its usage rows (one per billed LLM call) with the same
timestamp. Nothing else records how the turn ended, so the outcome and the guard verdict are
read back from the turn's flags and calls here. Pure functions: no database access.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from english_tutor.teacher.safety import CATEGORIES

LOCAL_TZ = ZoneInfo("Asia/Ho_Chi_Minh")  # every learner and admin is in Vietnam
VERDICT_FLAGS: dict[str, str] = {
    "guard_block": "block",
    "guard_support": "support",
    "guard_redirect": "redirect",
}
GUARD_CATEGORY_FLAGS: dict[str, str] = {f"guard_{c}": c for c in CATEGORIES}


@dataclass(frozen=True)
class Call:
    """One row of ``ai_usage_logs``: a billed (or estimated) LLM call."""

    turn_id: str
    session_id: str
    user_id: str | None
    role: str
    model: str
    provider: str
    prompt_version: str | None
    channel: str | None
    mode: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float | None
    ttft_ms: int | None
    fallback_used: bool
    cancelled: bool
    created_at: datetime

    @property
    def cost(self) -> float:
        return self.cost_usd or 0.0

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def is_answer(self) -> bool:
        """The teacher call whose answer the learner got (not a cancelled race loser)."""
        return self.role == "teacher" and not self.cancelled

    @property
    def bucket(self) -> str:
        """Cost series of the call: the teacher's answer, the guard, or a cancelled call."""
        if self.cancelled:
            return "cancelled"
        return "guard" if self.role == "guard" else "teacher"


@dataclass(frozen=True)
class MessageRow:
    """The columns of a ``messages`` row the overview needs (no text)."""

    session_id: str
    turn_id: str
    idx: int
    role: str
    guard_flags: tuple[str, ...]
    persona_id: str | None
    created_at: datetime


@dataclass(frozen=True)
class SessionInfo:
    """A session row, with the learner's level and age band from its snapshot."""

    session_id: str
    user_id: str
    scenario_id: str | None
    persona_id: str | None
    channel: str
    mode: str
    status: str
    started_at: datetime
    ended_at: datetime | None
    seconds: int
    cefr: str | None
    age_band: str | None


@dataclass
class TurnFact:
    """One turn: where it happened, how it ended and what it cost."""

    turn_id: str
    session_id: str
    user_id: str | None
    at: datetime
    persona_id: str | None = None
    channel: str | None = None
    mode: str | None = None
    scenario_id: str | None = None
    cefr: str | None = None
    age_band: str | None = None
    flags: frozenset[str] = frozenset()
    has_user: bool = False
    has_assistant: bool = False
    first_idx: int | None = None
    calls: list[Call] = field(default_factory=list)

    @property
    def answer(self) -> Call | None:
        return next((c for c in self.calls if c.is_answer), None)

    @property
    def guard_calls(self) -> list[Call]:
        return [c for c in self.calls if c.role == "guard"]

    @property
    def cost(self) -> float:
        return sum(c.cost for c in self.calls)

    @property
    def outcome(self) -> str:
        """opener, cancelled, blocked, fixed_reply (no model answered) or completed."""
        if not self.calls and self.first_idx == 0 and not self.flags & VERDICT_FLAGS.keys():
            return "opener"
        if "cancelled" in self.flags or (self.has_user and not self.has_assistant):
            return "cancelled"
        if "guard_block" in self.flags:
            return "blocked"
        if self.answer is None:
            return "fixed_reply"
        return "completed"

    @property
    def verdict(self) -> str:
        """The guard's verdict, or ``unavailable`` (guard failed) / ``unchecked`` (not run)."""
        for flag, verdict in VERDICT_FLAGS.items():
            if flag in self.flags:
                return verdict
        if "guard_unavailable" in self.flags:
            return "unavailable"
        if self.guard_calls:
            return "allow"
        return "unchecked"

    @property
    def categories(self) -> list[str]:
        return sorted(c for f, c in GUARD_CATEGORY_FLAGS.items() if f in self.flags)

    @property
    def is_learner_turn(self) -> bool:
        """A turn that answers the learner (every outcome but the session opener)."""
        return self.outcome != "opener"


def as_utc(value: datetime) -> datetime:
    """SQLite gives naive datetimes back; the app stores UTC."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def local(value: datetime) -> datetime:
    return as_utc(value).astimezone(LOCAL_TZ)


def session_info(row: Mapping[str, Any]) -> SessionInfo:
    """A SessionInfo from a ``sessions`` row (the snapshot is JSON, possibly missing)."""
    snapshot = row.get("snapshot") or {}
    learner = snapshot.get("learner") or {} if isinstance(snapshot, dict) else {}
    return SessionInfo(
        session_id=str(row["id"]),
        user_id=str(row["user_id"]),
        scenario_id=row.get("scenario_id"),
        persona_id=row.get("persona_id"),
        channel=row["channel"],
        mode=row["mode"],
        status=row["status"],
        started_at=as_utc(row["started_at"]),
        ended_at=as_utc(row["ended_at"]) if row.get("ended_at") else None,
        seconds=row.get("seconds") or 0,
        cefr=learner.get("cefr"),
        age_band=learner.get("age_band"),
    )


def build_turns(
    calls: Iterable[Call],
    message_rows: Iterable[MessageRow],
    sessions: Mapping[str, SessionInfo],
) -> list[TurnFact]:
    """Group calls and messages by turn and fill in the session's attributes; newest first."""
    turns: dict[str, TurnFact] = {}
    for row in message_rows:
        turn = turns.get(row.turn_id)
        if turn is None:
            turn = turns[row.turn_id] = TurnFact(
                turn_id=row.turn_id, session_id=row.session_id, user_id=None, at=row.created_at
            )
        turn.flags = turn.flags | frozenset(row.guard_flags)
        if row.role == "user":
            turn.has_user = True
        else:
            turn.has_assistant = True
            turn.persona_id = row.persona_id or turn.persona_id
        turn.first_idx = row.idx if turn.first_idx is None else min(turn.first_idx, row.idx)
    for call in calls:
        turn = turns.get(call.turn_id)
        if turn is None:  # its messages fall outside the window (written at another instant)
            turn = turns[call.turn_id] = TurnFact(
                turn_id=call.turn_id, session_id=call.session_id, user_id=None, at=call.created_at
            )
        turn.calls.append(call)
        turn.user_id = turn.user_id or call.user_id
        turn.channel = turn.channel or call.channel
        turn.mode = turn.mode or call.mode
    for turn in turns.values():
        info = sessions.get(turn.session_id)
        if info is None:
            continue
        turn.user_id = turn.user_id or info.user_id
        turn.channel = turn.channel or info.channel
        turn.mode = turn.mode or info.mode
        turn.persona_id = turn.persona_id or info.persona_id
        turn.scenario_id = info.scenario_id
        turn.cefr = info.cefr
        turn.age_band = info.age_band
    return sorted(turns.values(), key=lambda t: (t.at, t.turn_id), reverse=True)
