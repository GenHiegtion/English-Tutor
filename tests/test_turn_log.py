"""The one-line summary each turn writes to the log."""

import logging

import pytest

from conftest import collect, make_service, turn_ctx
from english_tutor.testing import FakeProvider, FakeSafetyClassifier, failure, reply

ASK = ("ask_question", {"question": "What do you like?", "expected_structure": "I like ..."})
SECRET = "my phone is 0912345678"


@pytest.fixture
def summaries(caplog):
    caplog.set_level(logging.INFO, logger="english_tutor.teacher.runner")

    def get():
        return [r for r in caplog.records if getattr(r, "event", None) == "turn_summary"]

    return get


async def open_chat(service):
    await service.open_session(
        session_id="s1", user_id="u1", channel="text", mode="free_chat", persona_id="lan"
    )


async def test_completed_turn_logs_one_summary_without_the_learners_words(stores, summaries):
    provider = FakeProvider([reply("<en>Nice! What do you like?</en>", [ASK])])
    service = make_service(stores, provider, safety=FakeSafetyClassifier())
    await open_chat(service)
    await collect(service, turn_ctx("t1", SECRET, mode="free_chat"))
    [record] = summaries()
    assert record.outcome == "completed" and record.turn_id == "t1"
    assert record.verdict == "allow" and record.terminal == "ask_question"
    assert record.total_ms >= 0 and record.segments == 1
    assert set(record.cost_by_role) == {"teacher", "guard"}
    assert [call["role"] for call in record.calls] == ["teacher", "guard"]
    assert record.cost_usd == pytest.approx(sum(record.cost_by_role.values()), abs=1e-6)
    assert "0912345678" not in record.getMessage()
    assert "Nice!" not in record.getMessage()


async def test_opener_failed_and_blocked_turns_are_logged(stores, summaries):
    provider = FakeProvider([failure(), reply("<en>Hello again.</en>")])
    service = make_service(stores, provider, safety=FakeSafetyClassifier(("hate",)))
    await open_chat(service)
    await collect(service, turn_ctx("t0", None, mode="free_chat"))
    await collect(service, turn_ctx("t1", "something hateful", mode="free_chat"))
    outcomes = [(r.turn_id, r.outcome) for r in summaries()]
    assert outcomes == [("t0", "opener"), ("t1", "blocked")]
    blocked = summaries()[-1]
    assert blocked.categories == ["hate"] and blocked.model is None


async def test_providers_down_is_logged_as_failed(stores, summaries):
    service = make_service(stores, FakeProvider([failure()]), FakeProvider([failure()]))
    await open_chat(service)
    await collect(service, turn_ctx("t0", None, mode="free_chat"))
    await collect(service, turn_ctx("t1", "hi there", mode="free_chat"))
    assert summaries()[-1].outcome == "failed"
