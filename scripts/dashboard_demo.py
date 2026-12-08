"""Local preview of the admin dashboard on made-up data (no database, no OpenRouter, no cost).

Builds a throwaway SQLite file with the app tables and ~45 days of synthetic sessions, turns,
flags, guard verdicts and usage rows, then serves the dashboard on it. Every name and sentence
is invented. The password comes from ENGLISH_TUTOR_DASHBOARD_PASSWORD, or a random one is made
and printed (it only opens this local demo).

Run:  uv run python scripts/dashboard_demo.py [--days 45] [--port 8100]
Then open http://127.0.0.1:8100/dashboard
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import secrets
import tempfile
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import uvicorn
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncEngine

from english_tutor.adapters.memory import (
    MemoryScenarioStore,
    load_seed_personas,
    load_seed_scenarios,
)
from english_tutor.adapters.sql import (
    METADATA,
    ai_usage_logs,
    create_engine,
    messages,
    scenarios,
    sessions,
    teacher_personas,
    users,
)
from english_tutor.api.app import create_app
from english_tutor.api.settings import DASHBOARD_PASSWORD_ENV, ApiSettings
from english_tutor.bootstrap import build_service
from english_tutor.dashboard.auth import DashboardKeys
from english_tutor.dashboard.reader import DashboardReader
from english_tutor.dashboard.routes import DashboardState

LEARNERS = ["Minh Anh", "Bảo Ngọc", "Gia Huy", "Thu Trang", "Đức Long", "Khánh Linh", "Quốc Bảo"]
AGE_BANDS = ["adult", "adult", "adult", "under_18", "senior"]
CEFRS = ["A1", "A2", "A2", "B1", "B1", "B2"]
LEARNER_LINES = [
    "I go to market yesterday.",
    "Can I have a coffee please?",
    "My favourite food is pho.",
    "I want to practice speaking.",
    "How much is this shirt?",
    "I like play football with friends.",
    "Sorry, I don't understand.",
]
TEACHER_LINES = [
    (
        "Gần đúng rồi em! Mình dùng quá khứ nhé.",
        "I went to the market yesterday. What did you buy?",
    ),
    ("Rất tốt!", "Of course. Would you like it hot or iced?"),
    ("Hay quá!", "Pho is delicious. Do you cook it at home?"),
    ("Mình luyện nói nhé.", "Tell me about your weekend."),
]
TEACHER_FLAGS = [
    "language_mismatch",
    "cefr_overshoot",
    "too_long",
    "address_mismatch",
    "ungrounded_number",
    "question_only",
    "asked_personal_info",
]
TEACHER_MODEL = ("anthropic/claude-haiku-5.5", "Anthropic")
FALLBACK_MODEL = ("anthropic/claude-haiku-5.5", "Google")
GUARD_MODEL = ("deepseek/deepseek-v4.1-flash-1017", "Wafer")


def _usage(rng: random.Random, **values: object) -> dict[str, object]:
    return {
        "input_tokens": rng.randint(300, 900),
        "output_tokens": rng.randint(40, 220),
        "cache_read_tokens": rng.randint(2000, 6000),
        "cache_write_tokens": rng.choice([0, 0, 0, 1800]),
        "ttft_ms": rng.randint(700, 2600),
        "fallback_used": False,
        "cancelled": False,
        **values,
    }


def _cost(row: dict[str, object]) -> float:
    if row["role"] == "guard":
        return round(0.00002 + int(row["input_tokens"]) * 1e-8, 6)
    return round(
        int(row["input_tokens"]) * 1e-6
        + int(row["cache_read_tokens"]) * 1e-7
        + int(row["cache_write_tokens"]) * 1.25e-6
        + int(row["output_tokens"]) * 5e-6,
        6,
    )


async def seed(engine: AsyncEngine, days: int, rng: random.Random) -> None:
    """Fill the app tables with made-up sessions spread over the last ``days`` days."""
    personas = load_seed_personas()
    scenario_refs = load_seed_scenarios()
    learner_ids = {name: uuid.uuid4() for name in LEARNERS}
    profiles = {uid: (rng.choice(CEFRS), rng.choice(AGE_BANDS)) for uid in learner_ids.values()}
    session_rows: list[dict] = []
    message_rows: list[dict] = []
    usage_rows: list[dict] = []
    now = datetime.now(UTC)
    for day in range(days):
        for _ in range(rng.randint(1, 6) + (days - day) // 10):
            uid = rng.choice(list(learner_ids.values()))
            cefr, age_band = profiles[uid]
            persona = rng.choice(personas)
            scenario = rng.choice(scenario_refs) if rng.random() < 0.6 else None
            mode = "scenario" if scenario else "free_chat"
            channel = "voice" if rng.random() < 0.25 else "text"
            sid = uuid.uuid4()
            started = now - timedelta(
                days=day, hours=rng.randint(0, 14), minutes=rng.randint(0, 59)
            )
            snapshot = {"learner": {"user_id": str(uid), "cefr": cefr, "age_band": age_band}}
            turns = rng.randint(3, 14)
            session_rows.append(
                {
                    "id": sid,
                    "user_id": uid,
                    "scenario_id": scenario.id if scenario else None,
                    "status": "done",
                    "channel": channel,
                    "mode": mode,
                    "persona_id": persona.id,
                    "prompt_version": "teacher#demo",
                    "snapshot": snapshot,
                    "started_at": started,
                    "ended_at": started + timedelta(minutes=turns),
                    "seconds": turns * 60,
                }
            )
            idx = 0
            for n in range(turns):
                at = started + timedelta(seconds=40 * n + rng.randint(0, 20))
                turn_id = f"t-{uuid.uuid4().hex[:20]}"
                base = {"session_id": sid, "turn_id": turn_id, "created_at": at}
                usage_base = {
                    "user_id": uid,
                    "session_id": sid,
                    "turn_id": turn_id,
                    "prompt_version": "teacher#demo",
                    "channel": channel,
                    "mode": mode,
                    "created_at": at,
                }
                if n == 0:  # the opener: fixed lines, no LLM
                    message_rows += [
                        {
                            **base,
                            "idx": idx,
                            "role": "user",
                            "text": "",
                            "content": [
                                {"type": "text", "text": "[System note: the session has started]"}
                            ],
                            "guard_flags": [],
                            "tool_statuses": {},
                            "persona_id": None,
                        },
                        {
                            **base,
                            "idx": idx + 1,
                            "role": "assistant",
                            "text": "Hello! Let's begin.",
                            "content": [{"type": "text", "text": "<en>Hello! Let's begin.</en>"}],
                            "guard_flags": [],
                            "tool_statuses": {},
                            "persona_id": persona.id,
                        },
                    ]
                    idx += 2
                    continue
                roll = rng.random()
                flags: list[str] = []
                verdict = "allow"
                if roll < 0.015:
                    verdict, flags = "block", ["guard_block", "guard_violence"]
                elif roll < 0.03:
                    verdict, flags = "support", ["guard_support", "guard_self_harm"]
                elif roll < 0.04 and age_band == "under_18":
                    verdict, flags = "redirect", ["guard_redirect", "guard_mature"]
                elif roll < 0.05:
                    flags = ["guard_unavailable"]
                learner_text = rng.choice(LEARNER_LINES)
                guard = {
                    **usage_base,
                    **_usage(
                        rng,
                        input_tokens=rng.randint(500, 800),
                        output_tokens=rng.randint(5, 20),
                        cache_read_tokens=0,
                        cache_write_tokens=0,
                        ttft_ms=rng.randint(350, 1400),
                    ),
                    "role": "guard",
                    "model": GUARD_MODEL[0],
                    "provider": GUARD_MODEL[1],
                }
                if "guard_unavailable" not in flags:
                    usage_rows.append(guard)
                cancelled = rng.random() < 0.04 and verdict == "allow"
                teacher_flags = [f for f in TEACHER_FLAGS if rng.random() < 0.025]
                if verdict == "block":
                    reply = ("Mình không nói về chuyện này nhé.", None)
                    usage_rows.append(
                        {
                            **usage_base,
                            **_usage(rng, output_tokens=0, ttft_ms=None, cancelled=True),
                            "role": "teacher",
                            "model": TEACHER_MODEL[0],
                            "provider": "unknown",
                        }
                    )
                    flags.append("teacher_restarted")
                else:
                    reply = rng.choice(TEACHER_LINES)
                    fallback = rng.random() < 0.05
                    model = FALLBACK_MODEL if fallback else TEACHER_MODEL
                    usage_rows.append(
                        {
                            **usage_base,
                            **_usage(rng, fallback_used=fallback, cancelled=cancelled),
                            "role": "teacher",
                            "model": model[0],
                            "provider": model[1],
                        }
                    )
                    if rng.random() < 0.08:  # the hedged race loser
                        usage_rows.append(
                            {
                                **usage_base,
                                **_usage(
                                    rng,
                                    output_tokens=0,
                                    ttft_ms=None,
                                    cancelled=True,
                                    fallback_used=True,
                                ),
                                "role": "teacher",
                                "model": FALLBACK_MODEL[0],
                                "provider": "unknown",
                            }
                        )
                    flags += teacher_flags
                if cancelled:
                    flags.append("cancelled")
                if channel == "voice" and rng.random() < 0.05:
                    flags.append("stt_low_confidence")
                prefix = "[Học viên nói]:" if channel == "voice" else "[Học viên viết]:"
                vi, en = reply
                assistant_text = f"<vi>{vi}</vi>" + (f"<en>{en}</en>" if en else "")
                content: list[dict] = [{"type": "text", "text": assistant_text}]
                statuses: dict = {}
                if en and rng.random() < 0.5:
                    tool_id = f"toolu_{uuid.uuid4().hex[:12]}"
                    content.append(
                        {
                            "type": "tool_use",
                            "id": tool_id,
                            "name": "ask_question",
                            "args": {"question": en, "expected_structure": "free"},
                        }
                    )
                message_rows += [
                    {
                        **base,
                        "idx": idx,
                        "role": "user",
                        "text": learner_text,
                        "content": [{"type": "text", "text": f"{prefix} {learner_text}"}],
                        "guard_flags": [f for f in flags if f.startswith("guard_")],
                        "tool_statuses": {},
                        "persona_id": None,
                    },
                    {
                        **base,
                        "idx": idx + 1,
                        "role": "assistant",
                        "text": " ".join(x for x in reply if x),
                        "content": content,
                        "guard_flags": sorted(set(flags)),
                        "tool_statuses": statuses,
                        "persona_id": persona.id,
                    },
                ]
                idx += 2
    for row in usage_rows:
        row["cost_usd"] = None if rng.random() < 0.003 else _cost(row)
    async with engine.begin() as conn:
        await conn.run_sync(METADATA.create_all)
        await conn.execute(
            insert(users),
            [
                {
                    "id": uid,
                    "name": name,
                    "level": profiles[uid][0],
                    "age_band": profiles[uid][1],
                    "disabled_at": None,
                }
                for name, uid in learner_ids.items()
            ],
        )
        await conn.execute(
            insert(teacher_personas),
            [
                {
                    **p.model_dump(include={"id", "name", "gender", "age_band", "personality"}),
                    "switch_greeting": p.switch_greeting,
                    "address": {k: v.model_dump() for k, v in p.address.items()},
                    "fillers": p.fillers,
                    "status": "published",
                }
                for p in personas
            ],
        )
        await conn.execute(
            insert(scenarios), [{**s.model_dump(), "active": True} for s in scenario_refs]
        )
        await conn.execute(insert(sessions), session_rows)
        await conn.execute(insert(messages), message_rows)
        await conn.execute(insert(ai_usage_logs), usage_rows)
    await engine.dispose()  # its connections belong to this event loop, not the server's
    print(f"seeded {len(session_rows)} sessions, {len(usage_rows)} usage rows")


def main() -> None:
    """Seed a temporary SQLite database and serve the dashboard on it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    db = Path(tempfile.mkdtemp(prefix="et-dashboard-")) / "demo.db"
    engine = create_engine(f"sqlite:///{db}")
    asyncio.run(seed(engine, args.days, random.Random(args.seed)))
    password = os.environ.get(DASHBOARD_PASSWORD_ENV) or secrets.token_urlsafe(12)
    if DASHBOARD_PASSWORD_ENV not in os.environ:
        print(f"demo password (this run only): {password}")
    dashboard = DashboardState(DashboardReader(engine), DashboardKeys(password))
    app = create_app(
        build_service(offline=True),
        MemoryScenarioStore.from_seed(),
        ApiSettings(auth_disabled=True),
        dashboard=dashboard,
    )
    print(f"open http://127.0.0.1:{args.port}/dashboard")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
