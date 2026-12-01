"""The admin dashboard: turn facts, report numbers, and the HTTP routes on a SQLite database."""

import uuid
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from sqlalchemy import insert

from english_tutor.adapters.memory import MemoryPersonaStore, MemoryScenarioStore
from english_tutor.adapters.sql import METADATA, SqlHistoryStore, create_engine, users
from english_tutor.api.app import create_app
from english_tutor.api.settings import ApiSettings
from english_tutor.config import ConfigError
from english_tutor.dashboard.auth import DashboardKeys, FailureThrottle
from english_tutor.dashboard.facts import Call, MessageRow, TurnFact, build_turns
from english_tutor.dashboard.reader import DashboardReader, _months
from english_tutor.dashboard.report import (
    Filters,
    ReportError,
    build_report,
    kpis,
    percentile,
    quality,
)
from english_tutor.dashboard.routes import DashboardState
from english_tutor.models import LearnerProfile
from english_tutor.teacher.context import LearnerInput, TurnContext
from english_tutor.teacher.runner import TeacherService
from english_tutor.testing import FakeProvider, FakeSafetyClassifier, reply

PASSWORD = "correct-horse-battery-staple"
USER = uuid.UUID("3f2b8c1e-0000-4000-8000-0000000000d1")
SESSION = "6c1d3e2a-0000-4000-8000-0000000000d1"
NOW = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)  # 16:00 in Vietnam
DAY = "2026-11-27"
ASK = ("ask_question", {"question": "What do you like?", "expected_structure": "I like ..."})
SECRET_LINE = "my phone number is 0912 345 678"


# ------------------------------------------------------------------------------ facts
def call(turn_id="t1", role="teacher", cost=0.001, **kw):
    values = {
        "turn_id": turn_id,
        "session_id": "s1",
        "user_id": "u1",
        "role": role,
        "model": "m",
        "provider": "p",
        "prompt_version": "v",
        "channel": "text",
        "mode": "free_chat",
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_tokens": 300,
        "cache_write_tokens": 0,
        "cost_usd": cost,
        "ttft_ms": 900,
        "fallback_used": False,
        "cancelled": False,
        "created_at": NOW,
    }
    return Call(**{**values, **kw})


def message(turn_id="t1", role="assistant", idx=1, flags=()):
    return MessageRow("s1", turn_id, idx, role, tuple(flags), "lan", NOW)


def turn_of(calls, rows):
    [turn] = build_turns(calls, rows, {})
    return turn


def test_outcome_and_verdict_come_from_flags_and_calls():
    opener = turn_of([], [message(role="user", idx=0), message(idx=1)])
    assert (opener.outcome, opener.verdict) == ("opener", "unchecked")
    done = turn_of([call(), call(role="guard")], [message(role="user", idx=2), message(idx=3)])
    assert (done.outcome, done.verdict) == ("completed", "allow")
    blocked = turn_of(
        [call(cancelled=True), call(role="guard")],
        [message(role="user", idx=2), message(idx=3, flags=["guard_block", "guard_hate"])],
    )
    assert (blocked.outcome, blocked.verdict, blocked.categories) == ("blocked", "block", ["hate"])
    no_answer = turn_of([], [message(role="user", idx=4)])  # cancelled before anything was said
    assert no_answer.outcome == "cancelled"
    fixed = turn_of([call(role="guard")], [message(idx=5, flags=["guard_support"])])
    assert (fixed.outcome, fixed.verdict) == ("fixed_reply", "support")
    failed_guard = turn_of([call()], [message(idx=7, flags=["guard_unavailable"])])
    assert failed_guard.verdict == "unavailable"


# ----------------------------------------------------------------------------- report
def window(days=1, **kw):
    start = date(2026, 11, 27)
    return Filters(start - timedelta(days=days - 1), start, **kw)


def answered(turn_id, flags=(), cost=0.002):
    return TurnFact(
        turn_id=turn_id,
        session_id="s1",
        user_id="u1",
        at=NOW,
        persona_id="lan",
        flags=frozenset(flags),
        has_user=True,
        has_assistant=True,
        first_idx=2,
        calls=[call(turn_id, cost=cost), call(turn_id, role="guard", cost=0.0001)],
    )


def test_filters_check_dates_and_give_the_previous_window():
    with pytest.raises(ReportError):
        Filters(date(2026, 11, 27), date(2026, 11, 26))
    with pytest.raises(ReportError):
        Filters(date(2025, 1, 1), date(2026, 11, 27))
    previous = window(7).previous()
    assert (previous.date_from, previous.date_to) == (date(2026, 11, 14), date(2026, 11, 20))
    assert window(persona_id="lan").keeps(answered("t1"))
    assert not window(persona_id="duc").keeps(answered("t1"))


def test_percentile_is_nearest_rank():
    assert percentile([], 50) is None
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95


def test_flag_rates_are_marked_over_their_threshold():
    turns = [answered(f"t{i}") for i in range(97)]
    turns += [answered("x1", ["address_mismatch"]), answered("x2", ["address_mismatch"])]
    turns += [answered("x3", ["address_mismatch", "refusal"])]
    rows = {r["flag"]: r for r in quality(turns)["teacher_flags"]}
    assert rows["address_mismatch"]["rate"] == pytest.approx(0.03)
    assert rows["address_mismatch"]["over"]  # 3% > 2%
    assert rows["refusal"]["over"]  # no threshold, but it should never happen
    assert not rows["cefr_overshoot"]["over"]


def test_report_totals_series_and_attention():
    turns = [answered("t1", ["address_mismatch"]), answered("t2")]
    report = build_report(turns, [answered("t0", cost=0.0001)], window(), {"u1": "Hà"})
    k = report["kpis"]
    assert k["learner_turns"] == 2 and k["sessions"] == 1 and k["learners"] == 1
    assert k["cost_usd"] == pytest.approx(0.0042)
    assert k["cost_by_bucket"] == {"teacher": 0.004, "guard": 0.0002, "cancelled": 0.0}
    assert k["flagged_rate"] == 0.5
    assert report["series"]["unit"] == "hour" and len(report["series"]["points"]) == 24
    assert sum(p["turns"] for p in report["series"]["points"]) == 2
    learner = report["breakdowns"]["learner"][0]
    assert (learner["name"], learner["label"]) == ("u1", "Hà")
    texts = " ".join(n["text"] for n in report["attention"])
    assert "address_mismatch" in texts and "previous period" in texts


def test_kpis_of_an_empty_window():
    k = kpis([])
    assert k["cost_usd"] == 0 and k["cost_per_turn"] is None and k["ttft_ms"]["p50"] is None


def test_months_compare_the_same_days_and_skip_missing_days():
    class Row:
        def __init__(self, at, cost, turn):
            self.created_at, self.cost_usd, self.turn_id = at, cost, turn
            self.role, self.cancelled, self.session_id, self.user_id = "teacher", False, "s", "u"
            self.input_tokens = self.output_tokens = 1
            self.cache_read_tokens = self.cache_write_tokens = 0

    rows = [
        Row(datetime(2026, 11, 2, 3, tzinfo=UTC), 1.0, "a"),
        Row(datetime(2026, 11, 20, 3, tzinfo=UTC), 5.0, "b"),
        Row(datetime(2026, 12, 1, 3, tzinfo=UTC), 2.0, "c"),
    ]
    out = {m["month"]: m for m in _months(rows, today=date(2026, 12, 3))["months"]}
    november = out["2026-11"]
    assert november["cost"] == 6.0 and november["turns"] == 2
    assert november["same_days"]["cost"] == 1.0 and november["same_days"]["turns"] == 1
    assert november["daily"][30] is None  # November has no 31st
    assert out["2026-12"]["daily"][0] == 2.0


# ------------------------------------------------------------------------------- auth
def test_cookies_are_signed_and_expire():
    keys = DashboardKeys(PASSWORD)
    token = keys.issue("session", 60, now=1000)
    assert keys.valid("session", token, now=1010)
    assert not keys.valid("session", token, now=1061)
    assert not keys.valid("device", token, now=1010)  # signed for another purpose
    stamp, _, signature = token.partition(".")
    assert not keys.valid("session", f"{int(stamp) + 999}.{signature}", now=1010)
    assert not DashboardKeys("another-password-123").valid("session", token, now=1010)
    assert keys.password_matches(PASSWORD) and not keys.password_matches(PASSWORD + "x")


def test_failure_throttle_blocks_after_the_limit():
    throttle = FailureThrottle(limit=2, window_s=60)
    throttle.record_failure()
    assert not throttle.blocked()
    throttle.record_failure()
    assert throttle.blocked()


def test_short_dashboard_password_is_refused():
    settings = ApiSettings(
        api_keys={"backend": "k" * 40}, database_url="x", dashboard_password="short"
    )
    with pytest.raises(ConfigError, match="DASHBOARD_PASSWORD"):
        settings.validate_for_production()
    env = {"ENGLISH_TUTOR_DASHBOARD_PASSWORD": PASSWORD}
    assert ApiSettings.from_env(env).dashboard_password == PASSWORD


# -------------------------------------------------------------------------- end to end
@pytest.fixture
async def engine(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'app.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(METADATA.create_all)
        await conn.execute(
            insert(users),
            [{"id": USER, "name": "Hà", "level": "A2", "age_band": "adult", "disabled_at": None}],
        )
    yield engine
    await engine.dispose()


def turn(turn_id, text):
    return TurnContext(
        session_id=SESSION,
        user_id=str(USER),
        turn_id=turn_id,
        channel="text",
        mode="free_chat",
        persona_id="lan",
        learner_input=LearnerInput(text=text, source="typed") if text else None,
        received_at=0.0,
    )


async def run(service, ctx):
    async for _ in service.run_turn(ctx):
        pass


@pytest.fixture
async def seeded(engine):
    history = SqlHistoryStore(engine, clock=lambda: NOW)
    personas = MemoryPersonaStore.from_seed()

    def service(categories=()):
        return TeacherService(
            primary=FakeProvider([reply("<en>Nice! What do you like?</en>", [ASK])] * 3),
            history=history,
            personas=personas,
            learners=None,  # type: ignore[arg-type]  # the profile is passed in
            safety=FakeSafetyClassifier(categories),
        )

    first = service()
    await first.open_session(
        session_id=SESSION,
        user_id=str(USER),
        channel="text",
        mode="free_chat",
        persona_id="lan",
        learner=LearnerProfile(user_id=str(USER), cefr="A2", age_band="adult"),
    )
    await run(first, turn("t0", None))
    await run(first, turn("t1", SECRET_LINE))
    await run(service(("hate",)), turn("t2", "something hateful"))
    return engine


def client(engine, password=PASSWORD):
    dashboard = DashboardState(DashboardReader(engine, cache_ttl_s=0), DashboardKeys(password))
    app = create_app(
        TeacherService(
            primary=FakeProvider([]),
            history=SqlHistoryStore(engine),
            personas=MemoryPersonaStore.from_seed(),
            learners=None,  # type: ignore[arg-type]
        ),
        MemoryScenarioStore.from_seed(),
        ApiSettings(auth_disabled=True),
        dashboard=dashboard,
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://test")


async def sign_in(http):
    response = await http.post("/dashboard/login", json={"password": PASSWORD})
    assert response.status_code == 200
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie and "samesite=strict" in cookie.lower() and "Secure" in cookie


async def test_dashboard_is_off_without_a_password(seeded):
    app = create_app(
        TeacherService(
            primary=FakeProvider([]),
            history=SqlHistoryStore(seeded),
            personas=MemoryPersonaStore.from_seed(),
            learners=None,  # type: ignore[arg-type]
        ),
        MemoryScenarioStore.from_seed(),
        ApiSettings(auth_disabled=True),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="https://test") as http:
        assert (await http.get("/dashboard")).status_code == 404
        assert (await http.get("/dashboard/api/report")).status_code == 404


async def test_sign_in_is_required_and_wrong_passwords_are_throttled(seeded):
    async with client(seeded) as http:
        page = await http.get("/dashboard")
        assert page.status_code == 200 and 'id="login"' in page.text
        assert "default-src 'none'" in page.headers["content-security-policy"]
        assert (await http.get("/dashboard/api/report")).status_code == 401
        for _ in range(10):
            wrong = await http.post("/dashboard/login", json={"password": "nope"})
            assert wrong.status_code == 401
        assert (await http.post("/dashboard/login", json={"password": PASSWORD})).status_code == 429
    http = client(seeded)
    http.cookies.set("et_dashboard", "9999999999.forged", domain="test")
    assert (await http.get("/dashboard/api/report")).status_code == 401
    await http.aclose()


async def test_report_reads_the_stored_turns(seeded):
    async with client(seeded) as http:
        await sign_in(http)
        page = await http.get("/dashboard")
        assert 'id="page-overview"' in page.text
        report = (await http.get(f"/dashboard/api/report?from={DAY}&to={DAY}")).json()
        k = report["kpis"]
        assert k["outcomes"]["opener"] == 1 and k["outcomes"]["completed"] == 1
        assert k["outcomes"]["blocked"] == 1
        assert k["verdicts"]["block"] == 1 and k["verdicts"]["allow"] == 1
        assert k["sessions"] == 1 and k["learners"] == 1 and k["cost_usd"] > 0
        assert report["safety"]["categories"]["hate"] == 1
        assert report["breakdowns"]["learner"][0]["label"] == "Hà"
        empty = (await http.get("/dashboard/api/report?from=2026-10-01&to=2026-10-02")).json()
        assert empty["kpis"]["turns"] == 0
        bad = await http.get("/dashboard/api/report?from=2026-11-28&to=2026-11-27")
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "bad_request"


async def test_turn_and_session_details_show_the_conversation(seeded):
    async with client(seeded) as http:
        await sign_in(http)
        listed = (await http.get(f"/dashboard/api/turns?from={DAY}&to={DAY}&verdict=block")).json()
        assert listed["total"] == 1 and listed["items"][0]["turn_id"] == "t2"
        detail = (await http.get("/dashboard/api/turn/t1")).json()
        learner, teacher = detail["messages"]
        assert learner["text"] == SECRET_LINE  # behind the password, as agreed
        assert teacher["segments"] == [{"lang": "en", "text": "Nice! What do you like?"}]
        assert teacher["tools"][0]["name"] == "ask_question"
        assert {c["role"] for c in detail["calls"]} == {"teacher", "guard"}
        assert (await http.get("/dashboard/api/turn/nope")).status_code == 404
        session = (await http.get(f"/dashboard/api/session/{SESSION}")).json()
        assert [t["turn_id"] for t in session["turns"]] == ["t0", "t1", "t2"]
        assert session["session"]["learner"] == "Hà" and session["totals"]["turns"] == 2
        sessions = (await http.get(f"/dashboard/api/sessions?from={DAY}&to={DAY}")).json()
        assert sessions["items"][0]["not_allowed"] == 1
        months = (await http.get("/dashboard/api/months")).json()
        assert months["months"][0]["month"] == "2026-11"
        options = (await http.get("/dashboard/api/options")).json()
        assert options["channels"] == ["text"] and options["modes"] == ["free_chat"]
