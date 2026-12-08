"""Everything the dashboard pages show, computed from a window of turns. Pure functions.

Amounts are USD as stored in ``ai_usage_logs.cost_usd`` (OpenRouter's bill, or the price
table's estimate when the bill did not come). Rates are fractions (0.05 = 5%).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any

from english_tutor.dashboard.facts import LOCAL_TZ, Call, TurnFact, local
from english_tutor.teacher.safety import CATEGORIES

MAX_WINDOW_DAYS = 400
RECENT_LIMIT = 25  # rows in the "latest" lists of the safety and quality pages
TOP_LIMIT = 50  # rows per breakdown table

# Alert thresholds from the teacher design: a flag above its share of answered turns is shown
# under "Needs attention". Flags without a documented threshold only show their rate.
FLAG_THRESHOLDS: dict[str, float] = {
    "address_mismatch": 0.02,
    "cefr_overshoot": 0.05,
    "asked_personal_info": 0.005,
}
# Flags of the teacher's answer (output checks and stream problems).
TEACHER_FLAGS: tuple[str, ...] = (
    "address_mismatch",
    "asked_personal_info",
    "cefr_overshoot",
    "language_mismatch",
    "too_long",
    "too_many_corrections",
    "ungrounded_number",
    "format_leak",
    "blocked_content",
    "question_only",
    "dropped_chars",
    "unclosed_tag",
    "max_tokens",
    "empty_turn",
    "refusal",
    "multi_terminal",
    "invalid_tool_args",
    "tool_not_allowed",
    "stream_error",
)
# Flags of the learner's message (input checks, mostly voice).
INPUT_FLAGS: tuple[str, ...] = (
    "maybe_cut_off",
    "input_truncated",
    "wrong_script",
    "stt_low_confidence",
    "stt_wrong_lang",
)
# Safety events counted on the safety page.
SAFETY_EVENTS: tuple[str, ...] = (
    "guard_unavailable",
    "guard_local_rule",
    "moderation_refused",
    "teacher_restarted",
)
# Flags that need a look whenever they happen at all.
ALWAYS_NOTABLE: tuple[str, ...] = (
    "blocked_content",
    "empty_turn",
    "refusal",
    "stream_error",
    "moderation_refused",
    "guard_local_rule",
)
OUTCOMES: tuple[str, ...] = ("completed", "fixed_reply", "blocked", "cancelled", "opener")
VERDICTS: tuple[str, ...] = ("allow", "support", "redirect", "block", "unavailable", "unchecked")
COST_BUCKETS: tuple[str, ...] = ("teacher", "guard", "cancelled")
TTFT_EDGES_MS: tuple[int, ...] = (500, 1000, 1500, 2000, 3000, 5000)
COST_JUMP = 2.0  # cost above this multiple of the previous period gets a note
FALLBACK_ALERT = 0.1  # share of answers from the fallback model
CANCELLED_ALERT = 0.2  # share of the cost spent on cancelled calls


class ReportError(ValueError):
    """A filter value the dashboard cannot use (bad dates, window too long)."""


@dataclass(frozen=True)
class Filters:
    """The window (local dates, both inclusive) and the turn attributes to keep."""

    date_from: date
    date_to: date
    channel: str | None = None
    mode: str | None = None
    persona_id: str | None = None
    scenario_id: str | None = None
    user_id: str | None = None
    session_id: str | None = None

    def __post_init__(self) -> None:
        if self.date_to < self.date_from:
            raise ReportError("the end date is before the start date")
        if self.days > MAX_WINDOW_DAYS:
            raise ReportError(f"choose at most {MAX_WINDOW_DAYS} days")

    @property
    def days(self) -> int:
        return (self.date_to - self.date_from).days + 1

    @property
    def start(self) -> datetime:
        """First instant of the window (aware, local midnight)."""
        return datetime.combine(self.date_from, time(), LOCAL_TZ)

    @property
    def end(self) -> datetime:
        """First instant after the window."""
        return datetime.combine(self.date_to + timedelta(days=1), time(), LOCAL_TZ)

    def previous(self) -> Filters:
        """The window of the same length just before this one, with the same filters."""
        span = timedelta(days=self.days)
        return Filters(
            self.date_from - span,
            self.date_to - span,
            self.channel,
            self.mode,
            self.persona_id,
            self.scenario_id,
            self.user_id,
            self.session_id,
        )

    def keeps(self, turn: TurnFact) -> bool:
        """Whether the turn matches every set attribute filter (the window is applied in SQL)."""
        wanted = (
            (self.channel, turn.channel),
            (self.mode, turn.mode),
            (self.persona_id, turn.persona_id),
            (self.scenario_id, turn.scenario_id),
            (self.user_id, turn.user_id),
            (self.session_id, turn.session_id),
        )
        return all(want is None or want == have for want, have in wanted)


# ------------------------------------------------------------------------------ helpers
def percentile(values: Sequence[float], pct: float) -> float | None:
    """Nearest-rank percentile; None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _calls(turns: Iterable[TurnFact]) -> list[Call]:
    return [c for t in turns for c in t.calls]


def _ttfts(calls: Iterable[Call]) -> list[float]:
    return [c.ttft_ms for c in calls if c.ttft_ms is not None]


def _latency(values: Sequence[float]) -> dict[str, float | None]:
    return {
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values) if values else None,
    }


def _tokens(calls: Iterable[Call]) -> dict[str, int]:
    calls = list(calls)
    return {
        "input": sum(c.input_tokens for c in calls),
        "cache_read": sum(c.cache_read_tokens for c in calls),
        "cache_write": sum(c.cache_write_tokens for c in calls),
        "output": sum(c.output_tokens for c in calls),
    }


def _money(value: float) -> float:
    return round(value, 6)


# --------------------------------------------------------------------------------- KPIs
def kpis(turns: Sequence[TurnFact]) -> dict[str, Any]:
    """Headline numbers of a window."""
    calls = _calls(turns)
    learner_turns = [t for t in turns if t.is_learner_turn]
    answered = [t for t in learner_turns if t.answer is not None]
    sessions = {t.session_id for t in turns}
    learners = {t.user_id for t in turns if t.user_id}
    cost = sum(c.cost for c in calls)
    by_bucket = {b: sum(c.cost for c in calls if c.bucket == b) for b in COST_BUCKETS}
    tokens = _tokens(calls)
    prompt = tokens["input"] + tokens["cache_read"] + tokens["cache_write"]
    answers = [t.answer for t in answered if t.answer is not None]
    guard_calls = [c for c in calls if c.role == "guard"]
    flagged = [t for t in answered if t.flags & set(TEACHER_FLAGS)]
    outcomes = Counter(t.outcome for t in turns)
    verdicts = Counter(t.verdict for t in learner_turns)
    return {
        "cost_usd": _money(cost),
        "cost_by_bucket": {b: _money(v) for b, v in by_bucket.items()},
        "turns": len(turns),
        "learner_turns": len(learner_turns),
        "answered_turns": len(answered),
        "sessions": len(sessions),
        "learners": len(learners),
        "calls": len(calls),
        "unpriced_calls": sum(1 for c in calls if c.cost_usd is None),
        "cost_per_turn": _money(cost / len(learner_turns)) if learner_turns else None,
        "cost_per_session": _money(cost / len(sessions)) if sessions else None,
        "cost_per_learner": _money(cost / len(learners)) if learners else None,
        "turns_per_session": len(learner_turns) / len(sessions) if sessions else None,
        "ttft_ms": _latency(_ttfts(answers)),
        "guard_ms": _latency(_ttfts(guard_calls)),
        "fallback_rate": _rate(sum(1 for c in answers if c.fallback_used), len(answers)),
        "flagged_rate": _rate(len(flagged), len(answered)),
        "cancelled_rate": _rate(outcomes["cancelled"], len(learner_turns)),
        "cache_hit_rate": _rate(tokens["cache_read"], prompt),
        "tokens": tokens,
        "outcomes": {o: outcomes[o] for o in OUTCOMES},
        "verdicts": {v: verdicts[v] for v in VERDICTS},
    }


# ------------------------------------------------------------------------------- series
def _bucket_keys(filters: Filters) -> tuple[str, list[str], Callable[[datetime], str]]:
    """Hourly buckets for a one-day window, daily ones otherwise."""
    if filters.days == 1:
        keys = [f"{h:02d}:00" for h in range(24)]
        return "hour", keys, lambda at: f"{local(at).hour:02d}:00"
    keys = [(filters.date_from + timedelta(days=i)).isoformat() for i in range(filters.days)]
    return "day", keys, lambda at: local(at).date().isoformat()


def series(turns: Sequence[TurnFact], filters: Filters) -> dict[str, Any]:
    """Per day (or hour) cost by bucket, turns, sessions, latency, flags and verdicts."""
    unit, keys, key_of = _bucket_keys(filters)
    grouped: dict[str, list[TurnFact]] = defaultdict(list)
    for turn in turns:
        grouped[key_of(turn.at)].append(turn)
    points = []
    for key in keys:
        group = grouped.get(key, [])
        calls = _calls(group)
        learner_turns = [t for t in group if t.is_learner_turn]
        answers = [t.answer for t in learner_turns if t.answer is not None]
        verdicts = Counter(t.verdict for t in learner_turns)
        points.append(
            {
                "key": key,
                "cost": {
                    b: _money(sum(c.cost for c in calls if c.bucket == b)) for b in COST_BUCKETS
                },
                "turns": len(learner_turns),
                "sessions": len({t.session_id for t in group}),
                "learners": len({t.user_id for t in group if t.user_id}),
                "ttft_p50": percentile(_ttfts(answers), 50),
                "ttft_p95": percentile(_ttfts(answers), 95),
                "guard_p50": percentile(_ttfts(c for c in calls if c.role == "guard"), 50),
                "flagged": sum(1 for t in learner_turns if t.flags & set(TEACHER_FLAGS)),
                "answered": len(answers),
                "verdicts": {v: verdicts[v] for v in VERDICTS},
            }
        )
    return {"unit": unit, "points": points}


# ---------------------------------------------------------------------------- breakdowns
def _call_dimensions() -> dict[str, Callable[[TurnFact, Call], str | None]]:
    return {
        "role": lambda _, c: c.role,
        "model": lambda _, c: c.model,
        "provider": lambda _, c: c.provider,
        "model_provider": lambda _, c: f"{c.model} @ {c.provider}",
        "persona": lambda t, _: t.persona_id,
        "channel_mode": lambda t, _: f"{t.channel or '?'} / {t.mode or '?'}",
        "scenario": lambda t, _: t.scenario_id,
        "prompt_version": lambda _, c: c.prompt_version,
        "cefr": lambda t, _: t.cefr,
        "age_band": lambda t, _: t.age_band,
        "learner": lambda t, _: t.user_id,
        "session": lambda t, _: t.session_id,
    }


def breakdowns(turns: Sequence[TurnFact], names: dict[str, str]) -> dict[str, list[dict]]:
    """Cost, calls, turns and tokens per value of each dimension, costliest first."""
    total = sum(t.cost for t in turns) or 0.0
    out: dict[str, list[dict]] = {}
    for dim, key_of in _call_dimensions().items():
        rows: dict[str, dict[str, Any]] = {}
        for turn in turns:
            for call in turn.calls:
                name = key_of(turn, call) or "(none)"
                row = rows.setdefault(
                    name,
                    {
                        "name": name,
                        "calls": 0,
                        "turns": set(),
                        "cost": 0.0,
                        "cancelled": 0.0,
                        "input": 0,
                        "cache_read": 0,
                        "cache_write": 0,
                        "output": 0,
                    },
                )
                row["calls"] += 1
                row["turns"].add(turn.turn_id)
                row["cost"] += call.cost
                row["cancelled"] += call.cost if call.cancelled else 0.0
                row["input"] += call.input_tokens
                row["cache_read"] += call.cache_read_tokens
                row["cache_write"] += call.cache_write_tokens
                row["output"] += call.output_tokens
        ranked = sorted(rows.values(), key=lambda r: (-r["cost"], r["name"]))[:TOP_LIMIT]
        for row in ranked:
            row["turns"] = len(row["turns"])
            row["share"] = row["cost"] / total if total else None
            row["cost"] = _money(row["cost"])
            row["cancelled"] = _money(row["cancelled"])
            row["cost_per_turn"] = _money(row["cost"] / row["turns"]) if row["turns"] else None
            row["label"] = names.get(row["name"]) if dim == "learner" else None
        out[dim] = ranked
    return out


# -------------------------------------------------------------------------------- safety
def _turn_ref(turn: TurnFact) -> dict[str, Any]:
    return {
        "turn_id": turn.turn_id,
        "session_id": turn.session_id,
        "at": local(turn.at).isoformat(timespec="seconds"),
        "persona_id": turn.persona_id,
        "channel": turn.channel,
        "mode": turn.mode,
        "age_band": turn.age_band,
        "cefr": turn.cefr,
        "outcome": turn.outcome,
        "verdict": turn.verdict,
        "categories": turn.categories,
        "flags": sorted(turn.flags),
        "cost": _money(turn.cost),
    }


def safety(turns: Sequence[TurnFact]) -> dict[str, Any]:
    """Guard verdicts, categories, failures, latency and cost; the latest non-allow turns."""
    learner_turns = [t for t in turns if t.is_learner_turn]
    guard_calls = [c for t in turns for c in t.guard_calls]
    checked = [t for t in learner_turns if t.verdict != "unchecked"]
    by_age: dict[str, Counter[str]] = defaultdict(Counter)
    for turn in learner_turns:
        by_age[turn.age_band or "(unknown)"][turn.verdict] += 1
    categories = Counter(c for t in learner_turns for c in t.categories)
    notable = [t for t in learner_turns if t.verdict not in ("allow", "unchecked")]
    return {
        "checked_turns": len(checked),
        "verdicts": dict(Counter(t.verdict for t in learner_turns)),
        "categories": {c: categories[c] for c in CATEGORIES},
        "events": {e: sum(1 for t in learner_turns if e in t.flags) for e in SAFETY_EVENTS},
        "guard_calls": len(guard_calls),
        "guard_fallback_calls": sum(1 for c in guard_calls if c.fallback_used),
        "guard_estimated_calls": sum(1 for c in guard_calls if c.cancelled),
        "guard_cost": _money(sum(c.cost for c in guard_calls)),
        "guard_ms": _latency(_ttfts(guard_calls)),
        "unavailable_rate": _rate(
            sum(1 for t in learner_turns if t.verdict == "unavailable"), len(checked)
        ),
        "by_age_band": {age: dict(counts) for age, counts in sorted(by_age.items())},
        "latest": [_turn_ref(t) for t in notable[:RECENT_LIMIT]],
    }


# ------------------------------------------------------------------------------- quality
def _flag_row(flag: str, flagged: int, answered: int) -> dict[str, Any]:
    rate = _rate(flagged, answered)
    threshold = FLAG_THRESHOLDS.get(flag)
    over = rate is not None and (
        (threshold is not None and rate > threshold) or (flag in ALWAYS_NOTABLE and flagged > 0)
    )
    return {"flag": flag, "count": flagged, "rate": rate, "threshold": threshold, "over": over}


def quality(turns: Sequence[TurnFact]) -> dict[str, Any]:
    """Rate of every teacher and input flag, per teacher and per CEFR level."""
    answered = [t for t in turns if t.is_learner_turn and t.answer is not None]
    learner_turns = [t for t in turns if t.is_learner_turn]
    known = set(TEACHER_FLAGS) | set(INPUT_FLAGS) | set(SAFETY_EVENTS) | {"cancelled"}
    other = Counter(
        f for t in learner_turns for f in t.flags if f not in known and not f.startswith("guard_")
    )

    def table(group: Sequence[TurnFact], flags: Iterable[str]) -> list[dict[str, Any]]:
        return [_flag_row(f, sum(1 for t in group if f in t.flags), len(group)) for f in flags]

    def matrix(key_of: Callable[[TurnFact], str | None]) -> list[dict[str, Any]]:
        groups: dict[str, list[TurnFact]] = defaultdict(list)
        for turn in answered:
            groups[key_of(turn) or "(none)"].append(turn)
        return [
            {
                "name": name,
                "answered": len(group),
                "flagged_rate": _rate(
                    sum(1 for t in group if t.flags & set(TEACHER_FLAGS)), len(group)
                ),
                "rates": {
                    f: _rate(sum(1 for t in group if f in t.flags), len(group))
                    for f in TEACHER_FLAGS
                },
            }
            for name, group in sorted(groups.items(), key=lambda kv: -len(kv[1]))
        ]

    flagged = [t for t in answered if t.flags & set(TEACHER_FLAGS)]
    return {
        "answered_turns": len(answered),
        "teacher_flags": table(answered, TEACHER_FLAGS),
        "input_flags": table(learner_turns, INPUT_FLAGS),
        "other_flags": [{"flag": f, "count": n} for f, n in other.most_common()],
        "by_persona": matrix(lambda t: t.persona_id),
        "by_cefr": matrix(lambda t: t.cefr),
        "by_channel_mode": matrix(lambda t: f"{t.channel or '?'} / {t.mode or '?'}"),
        "latest": [_turn_ref(t) for t in flagged[:RECENT_LIMIT]],
    }


# ------------------------------------------------------------------------------- latency
def _histogram(values: Sequence[float]) -> list[dict[str, Any]]:
    edges = [0, *TTFT_EDGES_MS]
    bins = []
    for low, high in zip(edges, [*TTFT_EDGES_MS, None], strict=True):
        count = sum(1 for v in values if v >= low and (high is None or v < high))
        label = f"{low / 1000:g}–{high / 1000:g}s" if high else f"≥{low / 1000:g}s"
        bins.append({"label": label, "count": count})
    return bins


def latency(turns: Sequence[TurnFact]) -> dict[str, Any]:
    """Time to first token per model and provider, fallback and cancelled-call rates."""
    calls = _calls(turns)
    groups: dict[tuple[str, str, str], list[Call]] = defaultdict(list)
    for call in calls:
        groups[(call.role, call.model, call.provider)].append(call)
    rows = []
    for (role, model, provider), group in groups.items():
        live = [c for c in group if not c.cancelled]
        values = _ttfts(live)
        rows.append(
            {
                "role": role,
                "model": model,
                "provider": provider,
                "calls": len(group),
                "cancelled": len(group) - len(live),
                "fallback_rate": _rate(sum(1 for c in group if c.fallback_used), len(group)),
                **{f"ttft_{k}": v for k, v in _latency(values).items()},
                "cost": _money(sum(c.cost for c in group)),
                "cost_per_call": _money(sum(c.cost for c in group) / len(group)),
                "output_tokens_avg": sum(c.output_tokens for c in live) / len(live)
                if live
                else None,
            }
        )
    rows.sort(key=lambda r: (r["role"], -r["calls"]))
    answers = [t.answer for t in turns if t.answer is not None]
    by_channel: dict[str, list[float]] = defaultdict(list)
    for turn in turns:
        if (answer := turn.answer) is not None and answer.ttft_ms is not None:
            by_channel[turn.channel or "?"].append(answer.ttft_ms)
    return {
        "teacher": _latency(_ttfts(answers)),
        "guard": _latency(_ttfts(c for c in calls if c.role == "guard")),
        "histogram": _histogram(_ttfts(answers)),
        "guard_histogram": _histogram(_ttfts(c for c in calls if c.role == "guard")),
        "by_channel": {ch: _latency(v) for ch, v in sorted(by_channel.items())},
        "models": rows,
    }


# ------------------------------------------------------------------------- attention list
def _note(level: str, page: str, text: str, flag: str | None = None) -> dict[str, Any]:
    return {"level": level, "page": page, "text": text, "flag": flag}


def attention(current: dict[str, Any], previous: dict[str, Any]) -> list[dict[str, Any]]:
    """Short notes for the overview: flags over threshold, failures, cost jumps."""
    notes: list[dict[str, Any]] = []
    for row in current["quality"]["teacher_flags"]:
        if not row["over"]:
            continue
        limit = row["threshold"]
        why = f"above the {limit:.1%} threshold" if limit is not None else "should not happen"
        text = f"{row['flag']}: {row['count']} turns ({row['rate']:.1%}), {why}"
        notes.append(_note("warning", "quality", text, row["flag"]))
    events = current["safety"]["events"]
    for event in ("guard_unavailable", "guard_local_rule", "moderation_refused"):
        if events.get(event):
            notes.append(_note("warning", "safety", f"{event}: {events[event]} turns", event))
    k = current["kpis"]
    if n := k["unpriced_calls"]:
        text = f"{n} call{'s' if n > 1 else ''} without a price (missing from the price table)"
        notes.append(_note("info", "cost", text))
    if previous["cost_usd"] and k["cost_usd"] > COST_JUMP * previous["cost_usd"]:
        ratio = k["cost_usd"] / previous["cost_usd"]
        notes.append(_note("info", "cost", f"Cost is {ratio:.1f}x the previous period"))
    if (rate := k["fallback_rate"]) and rate > FALLBACK_ALERT:
        notes.append(_note("warning", "latency", f"{rate:.0%} of answers came from the fallback"))
    cancelled = k["cost_by_bucket"]["cancelled"]
    if k["cost_usd"] and cancelled / k["cost_usd"] > CANCELLED_ALERT:
        share = cancelled / k["cost_usd"]
        notes.append(_note("info", "cost", f"{share:.0%} of the cost went to cancelled calls"))
    return notes


def build_report(
    turns: Sequence[TurnFact],
    previous_turns: Sequence[TurnFact],
    filters: Filters,
    names: dict[str, str],
) -> dict[str, Any]:
    """The whole payload of ``/dashboard/api/report``."""
    current = kpis(turns)
    before = kpis(previous_turns)
    report: dict[str, Any] = {
        "window": {
            "from": filters.date_from.isoformat(),
            "to": filters.date_to.isoformat(),
            "days": filters.days,
            "previous_from": filters.previous().date_from.isoformat(),
            "previous_to": filters.previous().date_to.isoformat(),
            "timezone": str(LOCAL_TZ),
        },
        "kpis": current,
        "previous": before,
        "series": series(turns, filters),
        "breakdowns": breakdowns(turns, names),
        "safety": safety(turns),
        "quality": quality(turns),
        "latency": latency(turns),
    }
    report["attention"] = attention(report, before)
    return report


def session_rows(turns: Sequence[TurnFact], names: dict[str, str]) -> list[dict[str, Any]]:
    """One row per session of the window, latest activity first."""
    groups: dict[str, list[TurnFact]] = defaultdict(list)
    for turn in turns:
        groups[turn.session_id].append(turn)
    rows = []
    for session_id, group in groups.items():
        first = group[-1]  # turns are newest first
        learner_turns = [t for t in group if t.is_learner_turn]
        flagged = sum(1 for t in learner_turns if t.flags & set(TEACHER_FLAGS))
        verdicts = Counter(t.verdict for t in learner_turns)
        rows.append(
            {
                "session_id": session_id,
                "user_id": first.user_id,
                "learner": names.get(first.user_id or ""),
                "persona_id": group[0].persona_id,
                "channel": first.channel,
                "mode": first.mode,
                "scenario_id": first.scenario_id,
                "cefr": first.cefr,
                "age_band": first.age_band,
                "first_at": local(first.at).isoformat(timespec="seconds"),
                "last_at": local(group[0].at).isoformat(timespec="seconds"),
                "turns": len(learner_turns),
                "cost": _money(sum(t.cost for t in group)),
                "flagged": flagged,
                "not_allowed": sum(
                    n for v, n in verdicts.items() if v in ("support", "redirect", "block")
                ),
                "cancelled": sum(1 for t in group if t.outcome == "cancelled"),
            }
        )
    rows.sort(key=lambda r: r["last_at"], reverse=True)
    return rows


def turn_row(turn: TurnFact, names: dict[str, str]) -> dict[str, Any]:
    """A row of the turns list."""
    answer = turn.answer
    guard = turn.guard_calls
    return {
        **_turn_ref(turn),
        "user_id": turn.user_id,
        "learner": names.get(turn.user_id or ""),
        "scenario_id": turn.scenario_id,
        "model": answer.model if answer else None,
        "provider": answer.provider if answer else None,
        "fallback": answer.fallback_used if answer else False,
        "ttft_ms": answer.ttft_ms if answer else None,
        "guard_ms": max((c.ttft_ms or 0 for c in guard), default=None),
        "input_tokens": sum(c.prompt_tokens for c in turn.calls),
        "output_tokens": sum(c.output_tokens for c in turn.calls),
        "calls": len(turn.calls),
    }
