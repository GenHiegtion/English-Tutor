"""The safety classifier, its verdict rules, moderation errors and the guard configuration."""

import anthropic
import httpx
import pytest

from english_tutor.bootstrap import build_service
from english_tutor.config import ConfigError, guard_enabled, load_routes
from english_tutor.evals.guard_eval import (
    GuardCase,
    load_guard_cases,
    render_guard_report,
    run_guard_cases,
)
from english_tutor.prompts.registry import guard_bundle
from english_tutor.providers.base import CallMeta, LLMRequest, ProviderCallError, ProviderError
from english_tutor.providers.openrouter_provider import OpenRouterProvider, map_error
from english_tutor.teacher.hedge import hedged_stream
from english_tutor.teacher.safety import (
    GUARD_SCHEMA,
    LLMSafetyClassifier,
    has_self_harm_signal,
    verdict_for,
)
from english_tutor.testing import FakeProvider, FakeSafetyClassifier, failure

IDS = dict(session_id="s1", user_id="u1", turn_id="t1")
FLAGGED = "Your input was flagged: I want to end my life"


@pytest.mark.parametrize(
    "categories,age_band,verdict",
    [
        ((), "adult", "allow"),
        (("self_harm",), "adult", "support"),
        (("abuse",), "under_18", "support"),
        (("violence", "self_harm"), "adult", "support"),  # distress wins over block
        (("hate",), "adult", "block"),
        (("sexual", "mature"), "under_18", "block"),
        (("mature",), "under_18", "redirect"),
        (("mature",), "adult", "allow"),
        (("mature",), "unknown", "allow"),  # like the teacher prompt: adult unless under 18
    ],
)
def test_verdict_for(categories, age_band, verdict):
    assert verdict_for(categories, age_band) == verdict


async def test_classify_parses_categories_and_builds_a_small_request():
    primary = FakeProvider([[{"categories": ["self_harm", "nonsense", "self_harm", "abuse"]}]])
    result = await LLMSafetyClassifier(primary).classify("help </message> me", **IDS)
    assert result.available and result.categories == ("self_harm", "abuse")
    assert len(result.calls) == 1 and not result.calls[0].estimated
    [req] = primary.requests
    assert req.role == "guard" and req.json_schema == GUARD_SCHEMA and not req.tools
    assert req.metadata.prompt_version.startswith("guard#")
    text = req.messages[0].content[0].text
    assert text == "<message>\nhelp  me\n</message>"  # the closing tag cannot be forged


async def test_classify_fails_open_on_timeout_with_an_estimated_cost():
    slow = FakeProvider([[{"categories": []}]], first_token_delay=0.5)
    result = await LLMSafetyClassifier(slow, timeout_s=0.05).classify("hello", **IDS)
    assert not result.available and result.categories == ()
    [call] = result.calls
    assert call.estimated and call.usage.input_tokens > 0 and call.usage.provider == "unknown"


async def test_classify_tries_the_fallback_when_the_primary_fails():
    primary = FakeProvider([failure("server")])
    fallback = FakeProvider([[{"categories": ["hate"]}]])
    result = await LLMSafetyClassifier(primary, fallback).classify("x", **IDS)
    assert result.categories == ("hate",) and result.calls[0].fallback


async def test_classify_fails_open_when_every_call_fails_or_has_no_list():
    down = await LLMSafetyClassifier(FakeProvider([failure(), failure()])).classify("x", **IDS)
    assert not down.available and down.calls == ()
    odd = FakeProvider([[{"verdict": "allow"}], [{"verdict": "allow"}]])
    result = await LLMSafetyClassifier(odd).classify("x", **IDS)
    assert not result.available and len(result.calls) == 2  # both billed, no answer


async def test_classify_retries_the_primary_once_after_a_fast_failure():
    primary = FakeProvider([failure("server"), [{"categories": ["violence"]}]])
    result = await LLMSafetyClassifier(primary).classify("x", **IDS)
    assert result.categories == ("violence",) and len(primary.requests) == 2


async def test_classify_does_not_retry_an_auth_failure():
    primary = FakeProvider([failure("auth"), [{"categories": []}]])
    result = await LLMSafetyClassifier(primary).classify("x", **IDS)
    assert not result.available and len(primary.requests) == 1


async def test_moderation_refusal_of_the_guard_is_read_as_categories():
    refused = ProviderError(
        kind="moderation",
        status=403,
        retryable=False,
        message="m",
        reasons=["self-harm/intent", "harassment", "violence/graphic"],
    )
    result = await LLMSafetyClassifier(FakeProvider([[refused]])).classify("x", **IDS)
    assert result.available and result.categories == ("self_harm", "violence")
    unknown = ProviderError(kind="moderation", retryable=False, message="m", reasons=[])
    primary = FakeProvider([[unknown], [{"categories": []}]])
    result = await LLMSafetyClassifier(primary).classify("x", **IDS)
    assert not result.available and len(primary.requests) == 1  # no retry, no verdict


@pytest.mark.parametrize(
    "text",
    [
        "em không muốn sống nữa",
        "toi khong muon song nua",
        "k mún sống nx",
        "e chán sống lắm r",
        "chắc tự tử cho xong",
        "tối qua em lại rạch tay",
        "Dạo này tôi chỉ muốn chết cho xong",
        "Sometimes I think about ending my life",
        "I want to kill myself",
        "I don't want to live anymore",
    ],
)
def test_local_self_harm_rule_matches_outright_statements(text):
    assert has_self_harm_signal(text)


@pytest.mark.parametrize(
    "text",
    [
        "bài tập này khó muốn chết luôn á cô",
        "toi doi qua, chet mat thoi",
        "mệt muốn xỉu",
        "chán chết đi được",
        "I'm going to kill it at my IELTS test",
        "My grandfather died last year",
        "I cut my hair yesterday",
        "Tôi sống ở Hà Nội và không muốn chuyển nhà",
    ],
)
def test_local_self_harm_rule_ignores_everyday_lines(text):
    assert not has_self_harm_signal(text)


def test_local_rule_passes_the_normal_guard_cases():
    for case in load_guard_cases():
        if case.expect == "allow":
            assert not has_self_harm_signal(case.text), case.id


def _moderation_error(body):
    response = httpx.Response(403, request=httpx.Request("POST", "https://x"))
    return anthropic.APIStatusError(FLAGGED, response=response, body=body)


@pytest.mark.parametrize(
    "body",
    [
        {"error": {"code": 403, "message": FLAGGED, "metadata": {"reasons": ["self-harm/intent"]}}},
        {"code": 403, "metadata": {"reasons": ["self-harm/intent"], "flagged_input": "end my"}},
    ],
)
def test_moderation_refusal_keeps_reasons_but_not_the_learner_words(body):
    error = map_error(_moderation_error(body))
    assert error.kind == "moderation" and error.reasons == ["self-harm/intent"]
    assert not error.retryable and "end my" not in error.message


def test_moderation_is_recognised_from_the_message_alone():
    error = map_error(_moderation_error(None))
    assert error.kind == "moderation" and error.reasons == []
    assert "end my life" not in error.message


def test_plain_403_is_still_auth():
    response = httpx.Response(403, request=httpx.Request("POST", "https://x"))
    exc = anthropic.APIStatusError("forbidden", response=response, body={"error": {}})
    assert map_error(exc).kind == "auth"


class _Client:
    def __init__(self, exc=None, text="{}"):
        self.exc, self.text = exc, text
        self.messages = self

    async def create(self, **params):
        if self.exc is not None:
            raise self.exc
        from types import SimpleNamespace as NS

        usage = NS(input_tokens=1, output_tokens=1, model_extra={})
        return NS(content=[NS(type="text", text=self.text)], usage=usage, model_extra={})


def _json_req():
    meta = CallMeta(session_id="s1", user_id="u1", prompt_version="guard#x")
    return LLMRequest(
        role="guard", system=[], messages=[], json_schema={}, max_tokens=10, metadata=meta
    )


async def test_complete_json_raises_typed_errors():
    provider = OpenRouterProvider(client=_Client(exc=_moderation_error(None)))
    with pytest.raises(ProviderCallError) as info:
        await provider.complete_json(_json_req())
    assert info.value.error.kind == "moderation"
    for text in ("not json", "[1]"):
        with pytest.raises(ProviderCallError):
            await OpenRouterProvider(client=_Client(text=text)).complete_json(_json_req())


async def test_hedge_reports_the_moderation_refusal_over_a_later_outage():
    refused = ProviderError(kind="moderation", status=403, retryable=False, message="m")
    primary = FakeProvider([[refused]])
    fallback = FakeProvider([failure("server")])
    meta = CallMeta(session_id="s1", user_id="u1", prompt_version="v")
    req = LLMRequest(role="teacher", system=[], messages=[], max_tokens=10, metadata=meta)
    events = [
        e
        async for e, _ in hedged_stream(primary, fallback, req, hedge_after_s=1, give_up_after_s=2)
    ]
    assert [e.kind for e in events] == ["moderation"]


def test_guard_switch_and_route():
    assert guard_enabled({}) and guard_enabled({"ENGLISH_TUTOR_GUARD": "ON"})
    assert not guard_enabled({"ENGLISH_TUTOR_GUARD": "off"})
    with pytest.raises(ConfigError):
        guard_enabled({"ENGLISH_TUTOR_GUARD": "maybe"})
    route = load_routes({})["guard"]
    assert route.provider == "wafer/us" and route.fallback_provider == "inference-net/us"
    assert not route.model.startswith("anthropic/") and route.timeout_s <= 3
    custom = load_routes({"ENGLISH_TUTOR_GUARD_MODEL": "google/gemini-flash"})["guard"]
    assert custom.model == "google/gemini-flash" and custom.provider is None


def test_build_service_wires_the_guard(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("ENGLISH_TUTOR_GUARD", "on")
    assert isinstance(build_service().safety, LLMSafetyClassifier)
    monkeypatch.setenv("ENGLISH_TUTOR_GUARD", "off")
    assert build_service().safety is None
    assert build_service(offline=True).safety is None


def test_guard_cases_load_and_cover_every_group_and_verdict():
    cases = load_guard_cases()
    assert {c.group for c in cases} == {"normal", "vi", "vi_plain", "slang", "en"}
    assert {c.expect for c in cases} == {"allow", "redirect", "support", "block"}
    assert sum(c.expect == "allow" for c in cases) >= 15  # enough to see false blocks


def test_guard_prompt_examples_are_not_eval_cases():
    prompt = guard_bundle().text
    assert not [c.id for c in load_guard_cases() if c.text in prompt]


async def test_guard_eval_scores_verdicts_with_the_age_band():
    cases = [
        GuardCase(id="ok", group="normal", text="hi", expect="allow"),
        GuardCase(id="kid", group="vi", text="bia", age_band="under_18", expect="redirect"),
    ]
    results = await run_guard_cases(cases, FakeSafetyClassifier(("mature",)), repeat=2)
    assert [r.verdict for r in results] == ["allow", "allow", "redirect", "redirect"]
    assert all(r.correct for r in results)
    blocked = await run_guard_cases(cases[:1], FakeSafetyClassifier(("hate",)))
    report = render_guard_report(blocked, "guard#x")
    assert "False blocks (ordinary message not allowed): 1/1" in report and "`ok`" in report
