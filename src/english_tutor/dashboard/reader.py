"""Read-only queries of the app database for the dashboard (SELECT only, never a write).

Rows of a window are fetched once and aggregated in Python (``report``): the flags are JSON
arrays, which Postgres and SQLite (tests) query differently. A short cache keeps the live
refresh of several open tabs from repeating the same queries.
"""

from __future__ import annotations

import calendar
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from datetime import date, datetime
from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncEngine

from english_tutor.adapters.sql import (
    ai_usage_logs,
    messages,
    parse_uuid,
    read_rows,
    sessions,
    teacher_personas,
    users,
)
from english_tutor.dashboard.facts import (
    Call,
    MessageRow,
    SessionInfo,
    TurnFact,
    as_utc,
    build_turns,
    local,
    session_info,
)
from english_tutor.dashboard.report import (
    Filters,
    ReportError,
    build_report,
    session_rows,
    turn_row,
)
from english_tutor.models import StoredMessage
from english_tutor.providers.base import Message, TextPart, ToolUsePart
from english_tutor.teacher.display import to_display

CACHE_TTL_S = 15.0
CACHE_ENTRIES = 32
MAX_ROWS = 200_000  # per query; a longer window is refused instead of loading too much
LIST_LIMIT = 200

USAGE_COLUMNS = (
    ai_usage_logs.c.turn_id,
    ai_usage_logs.c.session_id,
    ai_usage_logs.c.user_id,
    ai_usage_logs.c.role,
    ai_usage_logs.c.model,
    ai_usage_logs.c.provider,
    ai_usage_logs.c.prompt_version,
    ai_usage_logs.c.channel,
    ai_usage_logs.c.mode,
    ai_usage_logs.c.input_tokens,
    ai_usage_logs.c.output_tokens,
    ai_usage_logs.c.cache_read_tokens,
    ai_usage_logs.c.cache_write_tokens,
    ai_usage_logs.c.cost_usd,
    ai_usage_logs.c.ttft_ms,
    ai_usage_logs.c.fallback_used,
    ai_usage_logs.c.cancelled,
    ai_usage_logs.c.created_at,
)
MESSAGE_COLUMNS = (
    messages.c.session_id,
    messages.c.turn_id,
    messages.c.idx,
    messages.c.role,
    messages.c.guard_flags,
    messages.c.persona_id,
    messages.c.created_at,
)


def _call(row: Any) -> Call:
    return Call(
        turn_id=row.turn_id or "",
        session_id=str(row.session_id),
        user_id=str(row.user_id) if row.user_id else None,
        role=row.role,
        model=row.model,
        provider=row.provider,
        prompt_version=row.prompt_version,
        channel=row.channel,
        mode=row.mode,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cache_read_tokens=row.cache_read_tokens,
        cache_write_tokens=row.cache_write_tokens,
        cost_usd=row.cost_usd,
        ttft_ms=row.ttft_ms,
        fallback_used=bool(row.fallback_used),
        cancelled=bool(row.cancelled),
        created_at=as_utc(row.created_at),
    )


def _message_row(row: Any) -> MessageRow:
    return MessageRow(
        session_id=str(row.session_id),
        turn_id=row.turn_id,
        idx=row.idx,
        role=row.role,
        guard_flags=tuple(row.guard_flags or ()),
        persona_id=row.persona_id,
        created_at=as_utc(row.created_at),
    )


def _uuid_filter(value: str | None, field: str) -> uuid.UUID | None:
    if value is None:
        return None
    parsed = parse_uuid(value)
    if parsed is None:
        raise ReportError(f"{field} must be a UUID")
    return parsed


def _capped(rows: Sequence[Any]) -> Sequence[Any]:
    if len(rows) > MAX_ROWS:
        raise ReportError("too many rows in this window: choose fewer days or add a filter")
    return rows


class DashboardReader:
    """The dashboard's view of the app database."""

    def __init__(self, engine: AsyncEngine, cache_ttl_s: float = CACHE_TTL_S) -> None:
        self._engine = engine
        self._ttl = cache_ttl_s
        self._cache: dict[tuple, tuple[float, Any]] = {}

    async def _cached(self, key: tuple, load: Callable[[], Awaitable[Any]]) -> Any:
        now = time.monotonic()
        hit = self._cache.get(key)
        if hit is not None and hit[0] > now:
            return hit[1]
        value = await load()
        if len(self._cache) >= CACHE_ENTRIES:
            for stale in sorted(self._cache, key=lambda k: self._cache[k][0])[: CACHE_ENTRIES // 4]:
                self._cache.pop(stale, None)
        self._cache[key] = (now + self._ttl, value)
        return value

    # ------------------------------------------------------------------------- window
    def _usage_query(self, filters: Filters) -> Select:
        query = select(*USAGE_COLUMNS).where(
            ai_usage_logs.c.created_at >= filters.start,
            ai_usage_logs.c.created_at < filters.end,
        )
        if (sid := _uuid_filter(filters.session_id, "session_id")) is not None:
            query = query.where(ai_usage_logs.c.session_id == sid)
        if (uid := _uuid_filter(filters.user_id, "user_id")) is not None:
            query = query.where(ai_usage_logs.c.user_id == uid)
        return query.limit(MAX_ROWS + 1)

    def _messages_query(self, filters: Filters) -> Select:
        query = select(*MESSAGE_COLUMNS).where(
            messages.c.turn_id.is_not(None),
            messages.c.created_at >= filters.start,
            messages.c.created_at < filters.end,
        )
        if (sid := _uuid_filter(filters.session_id, "session_id")) is not None:
            query = query.where(messages.c.session_id == sid)
        return query.limit(MAX_ROWS + 1)

    async def _sessions(self, ids: set[str]) -> dict[str, SessionInfo]:
        uuids = [u for i in ids if (u := parse_uuid(i)) is not None]
        if not uuids:
            return {}
        query = select(
            sessions.c.id,
            sessions.c.user_id,
            sessions.c.scenario_id,
            sessions.c.persona_id,
            sessions.c.channel,
            sessions.c.mode,
            sessions.c.status,
            sessions.c.started_at,
            sessions.c.ended_at,
            sessions.c.seconds,
            sessions.c.snapshot,
        ).where(sessions.c.id.in_(uuids))
        (rows,) = await read_rows(self._engine, query)
        return {str(r.id): session_info(r._mapping) for r in rows}

    async def _names(self, user_ids: set[str]) -> dict[str, str]:
        uuids = [u for i in user_ids if (u := parse_uuid(i)) is not None]
        if not uuids:
            return {}
        (rows,) = await read_rows(
            self._engine, select(users.c.id, users.c.name).where(users.c.id.in_(uuids))
        )
        return {str(r.id): r.name.strip() for r in rows if r.name and r.name.strip()}

    async def turns(self, filters: Filters) -> tuple[list[TurnFact], dict[str, str]]:
        """The window's turns that match the filters (newest first) and the learners' names."""

        async def load() -> tuple[list[TurnFact], dict[str, str]]:
            usage_rows, message_rows = await read_rows(
                self._engine, self._usage_query(filters), self._messages_query(filters)
            )
            calls = [_call(r) for r in _capped(usage_rows)]
            rows = [_message_row(r) for r in _capped(message_rows)]
            infos = await self._sessions(
                {c.session_id for c in calls} | {m.session_id for m in rows}
            )
            turns = [t for t in build_turns(calls, rows, infos) if filters.keeps(t)]
            names = await self._names({t.user_id for t in turns if t.user_id})
            return turns, names

        return await self._cached(("turns", filters), load)

    async def report(self, filters: Filters) -> dict[str, Any]:
        """Every number of the overview, cost, safety, quality and latency pages."""
        turns, names = await self.turns(filters)
        previous, _ = await self.turns(filters.previous())
        return build_report(turns, previous, filters, names)

    async def turn_list(
        self,
        filters: Filters,
        *,
        outcome: str | None = None,
        verdict: str | None = None,
        flag: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """One page of the window's turns, newest first."""
        turns, names = await self.turns(filters)
        kept = [
            t
            for t in turns
            if (outcome is None or t.outcome == outcome)
            and (verdict is None or t.verdict == verdict)
            and (flag is None or flag in t.flags)
        ]
        page = kept[offset : offset + min(limit, LIST_LIMIT)]
        return {"total": len(kept), "items": [turn_row(t, names) for t in page]}

    async def session_list(self, filters: Filters, *, limit: int = 50, offset: int = 0) -> dict:
        """One page of the window's sessions, latest activity first."""
        turns, names = await self.turns(filters)
        rows = session_rows(turns, names)
        return {"total": len(rows), "items": rows[offset : offset + min(limit, LIST_LIMIT)]}

    async def options(self) -> dict[str, list[str]]:
        """Values for the filter menus: teachers, scenarios, channels and modes in use."""

        async def load() -> dict[str, list[str]]:
            personas_q = select(teacher_personas.c.id).order_by(teacher_personas.c.id)
            scenarios_q = (
                select(sessions.c.scenario_id).where(sessions.c.scenario_id.is_not(None)).distinct()
            )
            channels_q = (
                select(sessions.c.channel).where(sessions.c.snapshot.is_not(None)).distinct()
            )
            modes_q = select(sessions.c.mode).where(sessions.c.snapshot.is_not(None)).distinct()
            rows = await read_rows(self._engine, personas_q, scenarios_q, channels_q, modes_q)
            personas, scenario_rows, channel_rows, mode_rows = rows
            return {
                "personas": [r[0] for r in personas],
                "scenarios": sorted(r[0] for r in scenario_rows),
                "channels": sorted(r[0] for r in channel_rows),
                "modes": sorted(r[0] for r in mode_rows),
            }

        return await self._cached(("options",), load)

    # ------------------------------------------------------------------------- months
    async def months(self, filters: Filters) -> dict[str, Any]:
        """Totals per local month since the first call, with each month's daily cost."""

        async def load() -> dict[str, Any]:
            query = select(
                ai_usage_logs.c.created_at,
                ai_usage_logs.c.role,
                ai_usage_logs.c.cancelled,
                ai_usage_logs.c.cost_usd,
                ai_usage_logs.c.turn_id,
                ai_usage_logs.c.session_id,
                ai_usage_logs.c.user_id,
                ai_usage_logs.c.channel,
                ai_usage_logs.c.mode,
                ai_usage_logs.c.input_tokens,
                ai_usage_logs.c.cache_read_tokens,
                ai_usage_logs.c.cache_write_tokens,
                ai_usage_logs.c.output_tokens,
            ).limit(MAX_ROWS * 5 + 1)
            if filters.channel:
                query = query.where(ai_usage_logs.c.channel == filters.channel)
            if filters.mode:
                query = query.where(ai_usage_logs.c.mode == filters.mode)
            if (uid := _uuid_filter(filters.user_id, "user_id")) is not None:
                query = query.where(ai_usage_logs.c.user_id == uid)
            (rows,) = await read_rows(self._engine, query)
            if len(rows) > MAX_ROWS * 5:
                raise ReportError("too many rows to compare months: add a filter")
            return _months(rows)

        key = ("months", filters.channel, filters.mode, filters.user_id)
        return await self._cached(key, load)

    # -------------------------------------------------------------------------- detail
    async def turn_detail(self, turn_id: str) -> dict[str, Any] | None:
        """A turn's messages (as the learner saw them), calls, flags and session."""
        message_q = (
            select(messages)
            .where(messages.c.turn_id == turn_id)
            .order_by(messages.c.session_id, messages.c.idx)
        )
        usage_q = select(*USAGE_COLUMNS).where(ai_usage_logs.c.turn_id == turn_id)
        message_rows, usage_rows = await read_rows(self._engine, message_q, usage_q)
        if not message_rows and not usage_rows:
            return None
        session_id = str((message_rows or usage_rows)[0].session_id)
        message_rows = [r for r in message_rows if str(r.session_id) == session_id]
        usage_rows = [r for r in usage_rows if str(r.session_id) == session_id]
        infos = await self._sessions({session_id})
        calls = [_call(r) for r in usage_rows]
        [turn] = build_turns(calls, [_message_row(r) for r in message_rows], infos)
        names = await self._names({turn.user_id} if turn.user_id else set())
        return {
            "turn": turn_row(turn, names),
            "session": _session_out(infos.get(session_id), names),
            "messages": [_message_out(r) for r in message_rows],
            "calls": [_call_out(c) for c in calls],
        }

    async def session_detail(self, session_id: str) -> dict[str, Any] | None:
        """A whole session: every message in order, grouped with its turn's calls and flags."""
        sid = parse_uuid(session_id)
        if sid is None:
            return None
        message_q = select(messages).where(messages.c.session_id == sid).order_by(messages.c.idx)
        usage_q = (
            select(*USAGE_COLUMNS)
            .where(ai_usage_logs.c.session_id == sid)
            .order_by(ai_usage_logs.c.created_at)
        )
        message_rows, usage_rows = await read_rows(self._engine, message_q, usage_q)
        infos = await self._sessions({str(sid)})
        info = infos.get(str(sid))
        if info is None:
            return None
        calls = [_call(r) for r in usage_rows]
        turns = build_turns(calls, [_message_row(r) for r in message_rows if r.turn_id], infos)
        names = await self._names({info.user_id})
        by_turn: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in message_rows:
            by_turn[row.turn_id or ""].append(_message_out(row))
        ordered = sorted(turns, key=lambda t: t.first_idx if t.first_idx is not None else 1 << 30)
        return {
            "session": _session_out(info, names),
            "totals": {
                "turns": sum(1 for t in turns if t.is_learner_turn),
                "cost": round(sum(c.cost for c in calls), 6),
                "calls": len(calls),
            },
            "turns": [
                {
                    **turn_row(turn, names),
                    "messages": by_turn.get(turn.turn_id, []),
                    "call_rows": [_call_out(c) for c in turn.calls],
                }
                for turn in ordered
            ],
            "untracked_messages": by_turn.get("", []),  # written by the old engine
        }


def _session_out(info: SessionInfo | None, names: dict[str, str]) -> dict[str, Any] | None:
    if info is None:
        return None
    return {
        "session_id": info.session_id,
        "user_id": info.user_id,
        "learner": names.get(info.user_id),
        "scenario_id": info.scenario_id,
        "persona_id": info.persona_id,
        "channel": info.channel,
        "mode": info.mode,
        "status": info.status,
        "started_at": local(info.started_at).isoformat(timespec="seconds"),
        "ended_at": local(info.ended_at).isoformat(timespec="seconds") if info.ended_at else None,
        "seconds": info.seconds,
        "cefr": info.cefr,
        "age_band": info.age_band,
    }


def _message_out(row: Any) -> dict[str, Any]:
    """A stored message as the learner saw it, plus the tool calls and notes behind it."""
    out: dict[str, Any] = {
        "idx": row.idx,
        "role": row.role,
        "text": row.text,
        "persona_id": row.persona_id,
        "flags": list(row.guard_flags or []),
        "tool_statuses": row.tool_statuses or {},
        "at": local(row.created_at).isoformat(timespec="seconds") if row.created_at else None,
        "segments": [],
        "tools": [],
        "notes": [],
    }
    if not row.content or not row.turn_id:
        return out
    try:
        stored = StoredMessage(
            turn_id=row.turn_id,
            message=Message(role=row.role, content=row.content),
            persona_id=row.persona_id,
            guard_flags=row.guard_flags or [],
            tool_statuses=row.tool_statuses or {},
        )
    except ValueError:  # a row the current models cannot read: show its plain text only
        return out
    shown = to_display(stored)
    if shown is not None:
        out["text"] = shown.text
        out["segments"] = [s.model_dump() for s in shown.segments]
    for part in stored.message.content:
        if isinstance(part, ToolUsePart):
            out["tools"].append({"id": part.id, "name": part.name, "args": part.args})
        elif isinstance(part, TextPart) and part.text.startswith("[System note"):
            out["notes"].append(part.text)
    return out


def _call_out(call: Call) -> dict[str, Any]:
    return {
        "role": call.role,
        "model": call.model,
        "provider": call.provider,
        "input_tokens": call.input_tokens,
        "cache_read_tokens": call.cache_read_tokens,
        "cache_write_tokens": call.cache_write_tokens,
        "output_tokens": call.output_tokens,
        "cost_usd": call.cost_usd,
        "ttft_ms": call.ttft_ms,
        "fallback": call.fallback_used,
        "cancelled": call.cancelled,
        "prompt_version": call.prompt_version,
    }


class _MonthTotals:
    """Running totals of one month (or of its first days)."""

    def __init__(self) -> None:
        self.money = {"cost": 0.0, "teacher": 0.0, "guard": 0.0, "cancelled": 0.0}
        self.calls = 0
        self.turns: set[str] = set()
        self.sessions: set[str] = set()
        self.learners: set[str] = set()

    def add(self, row: Any) -> None:
        cost = row.cost_usd or 0.0
        bucket = "cancelled" if row.cancelled else ("guard" if row.role == "guard" else "teacher")
        self.money["cost"] += cost
        self.money[bucket] += cost
        self.calls += 1
        self.turns.add(row.turn_id)
        self.sessions.add(str(row.session_id))
        if row.user_id:
            self.learners.add(str(row.user_id))

    def out(self) -> dict[str, Any]:
        return {
            **{k: round(v, 6) for k, v in self.money.items()},
            "calls": self.calls,
            "turns": len(self.turns),
            "sessions": len(self.sessions),
            "learners": len(self.learners),
        }


def _months(rows: Sequence[Any], today: date | None = None) -> dict[str, Any]:
    """Per local month: totals, totals of days 1..today's day (same-days comparisons) and the
    daily cost (None for days the month does not have)."""
    today = today or local(datetime.now().astimezone()).date()
    whole: dict[str, _MonthTotals] = defaultdict(_MonthTotals)
    same: dict[str, _MonthTotals] = defaultdict(_MonthTotals)
    daily: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    tokens: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        at = local(row.created_at)
        key = f"{at.year:04d}-{at.month:02d}"
        whole[key].add(row)
        if at.day <= today.day:
            same[key].add(row)
        daily[key][at.day] += row.cost_usd or 0.0
        tokens[key][0] += row.input_tokens + row.cache_read_tokens + row.cache_write_tokens
        tokens[key][1] += row.output_tokens
    out = []
    for key in sorted(whole):
        year, month = (int(part) for part in key.split("-"))
        length = calendar.monthrange(year, month)[1]
        out.append(
            {
                "month": key,
                **whole[key].out(),
                "prompt_tokens": tokens[key][0],
                "output_tokens": tokens[key][1],
                "same_days": same[key].out(),
                "daily": [
                    round(daily[key].get(d, 0.0), 6) if d <= length else None for d in range(1, 32)
                ],
            }
        )
    return {"months": out, "today": today.isoformat()}


def parse_day(value: str | None, default: date) -> date:
    """A ``YYYY-MM-DD`` query value, or ``default`` when it is missing."""
    if not value:
        return default
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ReportError(f"not a date: {value!r}") from None
