"""Tests for the single native ``build_model`` entry point."""

from __future__ import annotations

import os
from collections.abc import Iterator
from types import SimpleNamespace

import ollama
import pydantic
import pytest
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.ollama import OllamaModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.models.openai_decisions import OpenAIDecisionsModel
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.models.typesafe import TypeSafeModel

import kompend.llm.models as mod
from kompend.agents.base.models import thinking_setting
from kompend.core.config import ReasoningEffort
from kompend.core.config._configs import ProviderEndpoint
from kompend.llm.models import _split_ref, build_model
from kompend.llm.providers import resolve_env_ref, set_provider_configs

_REAL_VISION_LOOKUP = mod.model_supports_vision


class TestSplitRef:
    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("ollama/qwen3", ("ollama", "qwen3", False)),
            ("openai:gpt-5.2", ("openai", "gpt-5.2", True)),
            ("ollama/hf.co/Qwen/Qwen3-4B", ("ollama", "hf.co/Qwen/Qwen3-4B", False)),
            ("deepseek:sub/model", ("deepseek", "sub/model", True)),
            ("ollama/gemma4:e2b", ("ollama", "gemma4:e2b", False)),
            ("a/b:c", ("a", "b:c", False)),
            ("a:b/c", ("a", "b/c", True)),
        ],
    )
    def test_first_separator_wins(self, given: str, expected: tuple[str, str, bool]) -> None:
        assert _split_ref(given) == expected

    @pytest.mark.parametrize("given", ["justamodelname", "/qwen3", ":qwen3"])
    def test_no_separator_raises(self, given: str) -> None:
        with pytest.raises(ValueError, match="Invalid model string"):
            _split_ref(given)


class TestBuildModelNative:
    def test_ollama_returns_native_model_with_default_base_url(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        m = build_model("ollama/qwen3")
        assert isinstance(m, OllamaModel)
        assert m.model_name == "qwen3"
        assert str(m.base_url).startswith("http://127.0.0.1:11434")

    def test_ollama_base_url_env_overrides_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://myhost:1234/v1")
        m = build_model("ollama/qwen3")
        assert str(m.base_url).rstrip("/") == "http://myhost:1234/v1"

    def test_ollama_multi_slash_model_name_preserved(self) -> None:
        assert build_model("ollama/hf.co/qwen3.6").model_name == "hf.co/qwen3.6"

    def test_openai_returns_responses_model(self) -> None:
        m = build_model("openai/gpt-5.2")
        assert isinstance(m, OpenAIResponsesModel)
        assert m.model_name == "gpt-5.2"

    def test_openai_chat_prefix(self) -> None:
        assert isinstance(build_model("openai-chat/gpt-5.2"), OpenAIChatModel)

    def test_anthropic_and_google_prefixes(self) -> None:
        assert isinstance(build_model("anthropic/claude-sonnet-4-5"), AnthropicModel)
        assert isinstance(build_model("google/gemini-2.5-flash"), GoogleModel)

    def test_colon_separator_native_provider(self) -> None:
        assert build_model("ollama:qwen3").model_name == "qwen3"
        assert build_model("openai:gpt-5").model_name == "gpt-5"

    def test_native_path_does_not_mutate_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
        build_model("ollama/qwen3")
        assert "OLLAMA_BASE_URL" not in os.environ

    def test_native_provider_override_forwards_credentials(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """[providers.google] api_key applies without GOOGLE_API_KEY in the env."""
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        set_provider_configs({"google": {"api_key": "literal-google-key"}})
        m = build_model("google/gemini-2.5-flash")
        assert isinstance(m, GoogleModel)


class TestBuildModelErrors:
    def test_unknown_prefix_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown"):
            build_model("nonexistent-provider/some-model")

    def test_no_separator_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid model string"):
            build_model("justamodelname")

    def test_space_in_string_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid model string"):
            build_model("ollama run qwen3")


class TestResolveEnvRef:
    def test_resolves_known_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_KEY", "sk-real-value")
        assert resolve_env_ref("${MY_KEY}") == "sk-real-value"

    def test_unset_var_returns_original(self) -> None:
        assert resolve_env_ref("${UNSET_VAR}") == "${UNSET_VAR}"

    def test_plain_and_empty(self) -> None:
        assert resolve_env_ref("plain-string") == "plain-string"
        assert resolve_env_ref("") == ""


class TestCustomEndpoints:
    """``[providers.<name>]`` blocks build native models on custom endpoints."""

    def test_user_provider_returns_openai_chat_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_LLAMA_KEY", "sk-llama-key")
        set_provider_configs({"my-llama": {"base_url": "http://localhost:8081/v1", "api_key": "${MY_LLAMA_KEY}"}})
        m = build_model("my-llama/mistral-nemo")
        assert isinstance(m, OpenAIChatModel)
        assert m.model_name == "mistral-nemo"
        assert str(m.base_url).rstrip("/") == "http://localhost:8081/v1"

    def test_keyless_endpoint_builds(self) -> None:
        set_provider_configs({"keyless": {"base_url": "http://localhost:9999/v1"}})
        m = build_model("keyless/some-model")
        assert isinstance(m, OpenAIChatModel)

    def test_api_type_dispatch(self) -> None:
        set_provider_configs(
            {
                "chat": {"base_url": "http://x/v1"},
                "responses": {"base_url": "http://x/v1", "api_type": "openai-responses"},
                "anthropic": {"base_url": "http://x/anthropic", "api_type": "anthropic", "api_key": "k"},
            }
        )
        assert isinstance(build_model("chat/m"), OpenAIChatModel)
        assert isinstance(build_model("responses/m"), OpenAIResponsesModel)
        anthropic = build_model("anthropic/m")
        assert isinstance(anthropic, AnthropicModel)
        assert str(anthropic.base_url).rstrip("/") == "http://x/anthropic"

    def test_invalid_api_type_rejected_by_schema(self) -> None:

        with pytest.raises(pydantic.ValidationError):
            ProviderEndpoint.model_validate({"base_url": "http://x/v1", "api_type": "grpc"})

    def test_multi_endpoint_single_provider_block(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """One provider name spans OpenAI, Anthropic and SystemOne endpoints."""
        monkeypatch.setenv("OPENCODE_API_KEY", "sk-multi")
        set_provider_configs(
            {
                "opencode-go": {
                    "base_url": "https://opencode.ai/inference/go/openai/v1",
                    "api_key": "${OPENCODE_API_KEY}",
                    "models": {
                        "qwen3.8-flash": {"api_type": "anthropic", "base_url": "https://opencode.ai/inference/go/anthropic"},
                        "jev-1.16": {"api_type": "system-one", "base_url": "https://opencode.ai/inference/systemone"},
                    },
                }
            }
        )
        chat = build_model("opencode-go/hy4-flash")
        assert isinstance(chat, OpenAIChatModel)
        assert str(chat.base_url).rstrip("/") == "https://opencode.ai/inference/go/openai/v1"

        anthropic = build_model("opencode-go/qwen3.8-flash")
        assert isinstance(anthropic, AnthropicModel)
        assert str(anthropic.base_url).rstrip("/") == "https://opencode.ai/inference/go/anthropic"

        decision = build_model("opencode-go/jev-1.16")
        assert isinstance(decision, SystemOneModel)
        assert decision.base_url.rstrip("/") == "https://opencode.ai/inference/systemone"

    def test_per_model_context_window_lands_on_profile(self) -> None:
        set_provider_configs({"prov": {"base_url": "http://x/v1", "context_window": 32768, "models": {"big": {"context_window": 200000}}}})
        assert build_model("prov/big").context_window == 200000
        assert build_model("prov/other").context_window == 32768

    def test_per_model_profile_override(self) -> None:
        set_provider_configs({"prov": {"base_url": "http://x/v1", "models": {"my-vlm": {"profile": {"supports_image_input": True}}}}})
        assert mod.model_supports_vision("prov/my-vlm") is True


class TestDecisionModelsViaBuildModel:
    """Decision models are ordinary model strings routed to native decision classes."""

    def test_typesafe_jev(self) -> None:
        m = build_model("typesafe/jev-latest")
        assert isinstance(m, TypeSafeModel)

    def test_system_one_via_native_prefix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SYSTEM_ONE_BASE_URL", "https://example.invalid/systemone")
        m = build_model("system-one/clm-latest")
        assert isinstance(m, SystemOneModel)

    def test_openai_decisions(self) -> None:
        m = build_model("openai-decisions/gpt-5")
        assert isinstance(m, OpenAIDecisionsModel)

    def test_decision_via_custom_provider_block(self) -> None:
        set_provider_configs({"ollama-cloud": {"base_url": "https://ollama.com/v1", "api_key": "k", "api_type": "system-one"}})
        m = build_model("ollama-cloud/clef")
        assert isinstance(m, SystemOneModel)
        assert m.base_url.rstrip("/") == "https://ollama.com/v1"


class TestThinkingSetting:
    def test_none_effort_omits_setting(self) -> None:
        assert thinking_setting(None) is None
        assert thinking_setting(ReasoningEffort.DEFAULT) is None

    def test_off_is_false(self) -> None:
        assert thinking_setting(ReasoningEffort.NONE) is False

    def test_levels_pass_through(self) -> None:
        assert thinking_setting(ReasoningEffort.LOW) == "low"
        assert thinking_setting(ReasoningEffort.HIGH) == "high"
        assert thinking_setting(ReasoningEffort.MAX) == "max"


class TestVisionSupport:
    def teardown_method(self) -> None:
        _REAL_VISION_LOOKUP.cache_clear()

    def test_google_profile_declares_image_input(self) -> None:
        assert mod.model_supports_vision("google/gemini-2.5-flash") is True

    def test_invalid_model_string_is_false(self) -> None:
        assert mod.model_supports_vision("no-separator") is False

    def test_ollama_probe_failure_is_conservative(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "_cached_ollama_num_ctx", lambda _name: None)

        def _fail(_name: str) -> None:
            raise ConnectionError("refused")

        monkeypatch.setattr(ollama, "show", _fail)
        assert mod.model_supports_vision("ollama/anything") is False


class TestResolveVlmModel:
    def teardown_method(self) -> None:
        _REAL_VISION_LOOKUP.cache_clear()

    def test_explicit_vlm_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "model_supports_vision", lambda _s: True)
        assert mod.resolve_vlm_model("openai/gpt-5.2", "openai/gpt-4o") == "openai/gpt-4o"

    def test_default_model_as_fallback_when_vision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "model_supports_vision", lambda _s: True)
        assert mod.resolve_vlm_model("openai/gpt-5.2", None) == "openai/gpt-5.2"

    def test_no_fallback_when_no_vision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "model_supports_vision", lambda _s: False)
        assert mod.resolve_vlm_model("openai/gpt-5.2", None) is None

    def test_no_vlm_no_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "model_supports_vision", lambda _s: True)
        assert mod.resolve_vlm_model(None, None) is None


class TestQueryOllamaContextLength:
    """``_query_ollama_num_ctx`` prefers the context the server actually loaded."""

    def test_loaded_context_from_ps_wins_over_metadata(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(mod.OLLAMA_CONTEXT_LENGTH_ENV, raising=False)
        monkeypatch.setattr(ollama, "ps", lambda: _ns(models=[_ns(name="m", model="m", context_length=65536)]))
        monkeypatch.setattr(ollama, "show", lambda _name: _ns(parameters="", modelinfo={"qwen3.context_length": 262144}))
        assert mod._query_ollama_num_ctx("m") == 65536

    def test_env_override_beats_ps(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(mod.OLLAMA_CONTEXT_LENGTH_ENV, "32768")
        monkeypatch.setattr(ollama, "ps", lambda: _ns(models=[_ns(name="m", model="m", context_length=65536)]))
        monkeypatch.setattr(ollama, "show", lambda _name: _ns(parameters="", modelinfo={}))
        assert mod._query_ollama_num_ctx("m") == 32768

    def test_ps_failure_falls_back_to_show(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(mod.OLLAMA_CONTEXT_LENGTH_ENV, raising=False)

        def _boom() -> object:
            raise RuntimeError("server down")

        monkeypatch.setattr(ollama, "ps", _boom)
        monkeypatch.setattr(ollama, "show", lambda _name: _ns(parameters="num_ctx 8192", modelinfo={}))
        assert mod._query_ollama_num_ctx("m") == 8192


@pytest.fixture(autouse=True)
def _provider_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Hosted-provider keys pydantic-ai's native providers read by default."""
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.setenv(key, "test-key")
    monkeypatch.setattr(mod, "_cached_ollama_num_ctx", lambda _name: None)
    yield
    set_provider_configs({})


def _ns(**kw: object) -> SimpleNamespace:
    return SimpleNamespace(**kw)
