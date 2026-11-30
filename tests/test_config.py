import pytest

from english_tutor.config import DEFAULT_ROUTES, ConfigError, load_routes


def test_defaults_when_nothing_is_set():
    assert load_routes({}) == DEFAULT_ROUTES


def test_model_and_fallback_overrides_apply_per_role():
    routes = load_routes(
        {
            "ENGLISH_TUTOR_TEACHER_MODEL": "openai/gpt-6-luna",
            "ENGLISH_TUTOR_TEACHER_FALLBACK_MODEL": "anthropic/claude-haiku-5.5",
            "ENGLISH_TUTOR_EXAMINER_MODEL": " anthropic/claude-opus-5.5 ",
        }
    )
    assert routes["teacher"].model == "openai/gpt-6-luna"
    assert routes["teacher"].fallback_model == "anthropic/claude-haiku-5.5"
    assert routes["teacher"].max_tokens == DEFAULT_ROUTES["teacher"].max_tokens
    assert routes["examiner"].model == "anthropic/claude-opus-5.5"
    assert routes["reporter"] == DEFAULT_ROUTES["reporter"]


def test_empty_keeps_default_and_none_disables_fallback():
    routes = load_routes(
        {"ENGLISH_TUTOR_TEACHER_MODEL": "", "ENGLISH_TUTOR_TEACHER_FALLBACK_MODEL": "None"}
    )
    assert routes["teacher"].model == DEFAULT_ROUTES["teacher"].model
    assert routes["teacher"].fallback_model is None


def test_teacher_falls_back_to_the_same_model_through_vertex():
    teacher = DEFAULT_ROUTES["teacher"]
    assert teacher.fallback_model == teacher.model
    assert teacher.provider is None and teacher.fallback_provider == "google-vertex"


def test_provider_overrides_apply():
    routes = load_routes(
        {
            "ENGLISH_TUTOR_TEACHER_PROVIDER": "amazon-bedrock",
            "ENGLISH_TUTOR_TEACHER_FALLBACK_PROVIDER": " azure/global ",
        }
    )
    assert routes["teacher"].provider == "amazon-bedrock"
    assert routes["teacher"].fallback_provider == "azure/global"
    tagged = load_routes({"ENGLISH_TUTOR_GUARD_PROVIDER": "sail-research/fp4/us"})
    assert tagged["guard"].provider == "sail-research/fp4/us"  # provider, quantization, region


def test_model_without_provider_clears_the_default_provider():
    routes = load_routes({"ENGLISH_TUTOR_TEACHER_FALLBACK_MODEL": "openai/gpt-6-luna"})
    assert routes["teacher"].fallback_model == "openai/gpt-6-luna"
    assert routes["teacher"].fallback_provider is None
    both = load_routes(
        {
            "ENGLISH_TUTOR_TEACHER_FALLBACK_MODEL": "anthropic/claude-haiku-5.5",
            "ENGLISH_TUTOR_TEACHER_FALLBACK_PROVIDER": "amazon-bedrock",
        }
    )
    assert both["teacher"].fallback_provider == "amazon-bedrock"


@pytest.mark.parametrize("bad", ["Google Vertex", "-vertex", "vertex/", "a/b/c/d", "a//b"])
def test_malformed_provider_slug_is_rejected(bad):
    with pytest.raises(ConfigError, match="ENGLISH_TUTOR_TEACHER_PROVIDER"):
        load_routes({"ENGLISH_TUTOR_TEACHER_PROVIDER": bad})


@pytest.mark.parametrize("bad", ["claude-haiku", "anthropic/", "/haiku", "anthropic/claude haiku"])
def test_malformed_model_id_is_rejected(bad):
    with pytest.raises(ConfigError, match="ENGLISH_TUTOR_TEACHER_MODEL"):
        load_routes({"ENGLISH_TUTOR_TEACHER_MODEL": bad})


def test_defaults_are_not_mutated():
    load_routes({"ENGLISH_TUTOR_TEACHER_MODEL": "openai/gpt-6-luna"})
    assert DEFAULT_ROUTES["teacher"].model == "anthropic/claude-haiku-5.5"
