"""Tests for ``discover_context_window`` cap coercion.

Regression coverage for the bug where a ``context_window_cap`` loaded from
TOML with env-var interpolation (e.g. ``context_window_cap = "${CTX_CAP}"``)
arrives as a string, causing ``TypeError: '<' not supported between
instances of 'str' and 'int'`` in the ``min()`` call.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from kompend.core.config._configs import ProviderEndpoint
from kompend.core.config.models.llm import LLMConfig
from kompend.core.utils.exceptions import LLMConfigurationError
from kompend.llm.context_window import (
    ContextSource,
    ContextWindow,
    _coerce_context_window_cap,
    _query_served_num_ctx,
    _split_model,
    answer_reserve_tokens,
    discover_context_window,
)
from kompend.llm.models import set_user_providers
from kompend.llm.user_providers import _user_providers


class TestCoerceContextWindowCap:
    def test_int_passthrough(self) -> None:
        assert _coerce_context_window_cap(65536) == 65536
        assert _coerce_context_window_cap(0) == 0

    def test_numeric_string_coerces(self) -> None:
        assert _coerce_context_window_cap("128000") == 128000
        assert _coerce_context_window_cap("65536") == 65536

    def test_none_returns_none(self) -> None:
        assert _coerce_context_window_cap(None) is None

    def test_unexpanded_env_placeholder_returns_none(self) -> None:
        # Unset env var leaves the literal ${VAR} placeholder.
        assert _coerce_context_window_cap("${KOMP_LLM_CONTEXT_WINDOW}") is None

    def test_empty_string_returns_none(self) -> None:
        assert _coerce_context_window_cap("") is None
        assert _coerce_context_window_cap("   ") is None

    def test_garbage_returns_none(self) -> None:
        assert _coerce_context_window_cap("abc") is None


class TestDiscoverContextWindowCap:
    """The cap must be applied regardless of whether it arrives as int or str."""

    def setup_method(self) -> None:
        self._patch_resolve()

    def teardown_method(self) -> None:
        patch.stopall()

    def test_int_cap_clamps(self) -> None:
        cw = discover_context_window("test/model", context_window_cap=30000)
        assert cw.max_input == 30000
        assert cw.max_output == 30000

    def test_string_cap_clamps(self) -> None:
        # Regression: this used to raise TypeError.
        cw = discover_context_window("test/model", context_window_cap="30000")
        assert cw.max_input == 30000
        assert cw.max_output == 30000

    def test_unexpanded_env_placeholder_ignored(self) -> None:
        # Regression: unset env var left a literal ${...} — must not crash.
        cw = discover_context_window("test/model", context_window_cap="${MISSING_VAR}")
        assert cw.max_input == 100000
        assert cw.max_output == 50000

    def test_none_cap_no_clamp(self) -> None:
        cw = discover_context_window("test/model", context_window_cap=None)
        assert cw.max_input == 100000
        assert cw.max_output == 50000
        assert cw.source == ContextSource.MODELS_DEV

    def _patch_resolve(self) -> None:
        # Bypass network/catalog lookups; supply deterministic limits.
        patcher = patch(
            "kompend.llm.context_window.resolve_model_limits",
            return_value=(100000, 50000),
        )
        patcher.start()


# ── _split_model ───────────────────────────────────────────────────────


class TestSplitModel:
    def test_slash_separator(self) -> None:
        assert _split_model("my-llama/mistral-nemo") == ("my-llama", "mistral-nemo")

    def test_colon_separator(self) -> None:
        assert _split_model("my-llama:mistral-nemo") == ("my-llama", "mistral-nemo")

    def test_multi_slash(self) -> None:
        assert _split_model("my-llama/hf.co/qwen3") == ("my-llama", "hf.co/qwen3")

    def test_slash_with_colon_in_model(self) -> None:
        assert _split_model("my-llama/gemma4:e2b") == ("my-llama", "gemma4:e2b")

    def test_no_separator_returns_empty_provider(self) -> None:
        assert _split_model("justamodel") == ("", "justamodel")


# ── discover_context_window: user-defined providers ───────────────────


class TestDiscoverContextWindowUserProvider:
    """User-defined providers supply context_window_cap from config."""

    def setup_method(self) -> None:
        set_user_providers(
            {
                "my-llama": {
                    "base_url": "http://localhost:8081/v1",
                    "context_window_cap": 32768,
                },
                "no-cap": {
                    "base_url": "http://localhost:9999/v1",
                },
            }
        )

    def teardown_method(self) -> None:
        set_user_providers({})

    def test_user_provider_cap_used(self) -> None:
        """User-defined provider with context_window_cap uses that value."""
        cw = discover_context_window("my-llama/mistral-nemo")
        assert cw.max_input == 32768
        assert cw.max_output == 32768
        assert cw.source == ContextSource.USER_PROVIDER

    def test_user_provider_no_cap_falls_through(self) -> None:
        """User-defined provider without context_window_cap falls through to fallback."""
        cw = discover_context_window("no-cap/some-model", fallback_max_input=64000, fallback_max_output=32000)
        assert cw.max_input == 64000
        assert cw.max_output == 32000
        assert cw.source == ContextSource.FALLBACK

    def test_user_provider_cap_with_global_cap(self) -> None:
        """Global context_window_cap can further clamp the user-provider cap."""
        cw = discover_context_window("my-llama/mistral-nemo", context_window_cap=16000)
        assert cw.max_input == 16000
        assert cw.max_output == 16000

    def test_user_provider_unknown_falls_through(self) -> None:
        """Unknown provider falls through to fallback."""
        cw = discover_context_window("unknown/model", fallback_max_input=64000, fallback_max_output=32000)
        assert cw.max_input == 64000
        assert cw.max_output == 32000
        assert cw.source == ContextSource.FALLBACK

    def test_the_content_window_travels_with_the_window(self) -> None:
        """``compile.llm.content_window_tokens`` rides on the window, so every stage obeys it."""
        cw = discover_context_window(
            "unknown/model",
            fallback_max_input=64000,
            fallback_max_output=32000,
            llm_config=LLMConfig(content_window_tokens=16000),
        )
        assert cw.max_input == 64000
        assert cw.content_window_tokens == 16000

    def test_no_content_window_leaves_the_window_uncapped(self) -> None:
        cw = discover_context_window("unknown/model", fallback_max_input=64000, fallback_max_output=32000)
        assert cw.content_window_tokens is None


class TestModelProfileWindow:
    """Native models missing from the catalogue take their pydantic-ai profile window."""

    def test_profile_window_wins_over_compile_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _missing(_model: str) -> tuple[int, int]:
            raise KeyError("jev-latest")

        monkeypatch.setattr("kompend.llm.context_window._user_providers", {})
        monkeypatch.setattr("kompend.llm.context_window.resolve_model_limits", _missing)
        monkeypatch.setattr(
            "kompend.llm.context_window._profile_context_window",
            lambda model: 32000 if model == "typesafe/jev-latest" else None,
        )

        cw = discover_context_window("typesafe/jev-latest", fallback_max_input=131072, fallback_max_output=32768)

        assert cw.max_input == 32000
        assert cw.max_output == 32000
        assert cw.source == ContextSource.MODEL_PROFILE


class TestCatalogueMissFallbackWarning:
    """A catalogue provider's unresolved model must not fall back silently."""

    def test_known_catalogue_provider_miss_warns(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        def _missing(_model: str) -> tuple[int, int]:
            raise KeyError("deepseek-v4.1-flash:1214")

        monkeypatch.setattr("kompend.llm.context_window._user_providers", {})
        monkeypatch.setattr("kompend.llm.context_window.resolve_model_limits", _missing)
        monkeypatch.setattr(
            "kompend.llm.context_window.catalog.provider",
            lambda provider_id: object() if provider_id == "ollama-cloud" else None,
        )

        with caplog.at_level("WARNING"):
            cw = discover_context_window(
                "ollama-cloud/deepseek-v4.1-flash:1214",
                fallback_max_input=32768,
                fallback_max_output=4096,
            )

        assert cw.source == ContextSource.FALLBACK
        assert any("deepseek-v4.1-flash:1214" in r.getMessage() and "kompend doctor" in r.getMessage() for r in caplog.records)

    def test_unknown_provider_fallback_stays_quiet(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        def _missing(_model: str) -> tuple[int, int]:
            raise KeyError("m")

        monkeypatch.setattr("kompend.llm.context_window._user_providers", {})
        monkeypatch.setattr("kompend.llm.context_window.resolve_model_limits", _missing)
        monkeypatch.setattr("kompend.llm.context_window.catalog.provider", lambda _provider_id: None)

        with caplog.at_level("WARNING"):
            cw = discover_context_window("custom/model", fallback_max_input=32768, fallback_max_output=4096)

        assert cw.source == ContextSource.FALLBACK
        assert not any("No models.dev limits" in r.getMessage() for r in caplog.records)


class TestDeprecatedProviderCapKey:
    """``context_window_cap`` left the schema; registration migrates it.

    A config still setting the old provider-level key must keep working (value
    migrated, deprecation warned) and must not reach strict schema validation.
    """

    def teardown_method(self) -> None:
        set_user_providers({})

    def test_migrates_to_context_window(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING"):
            set_user_providers({"prov": {"base_url": "http://x/v1", "context_window_cap": 16384}})

        assert discover_context_window("prov/any").max_input == 16384
        assert "context_window_cap" not in _user_providers["prov"]
        assert _user_providers["prov"]["context_window"] == 16384
        assert any("providers.prov.context_window_cap" in r.getMessage() for r in caplog.records)

    def test_canonical_key_wins_and_deprecated_is_dropped(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING"):
            set_user_providers({"prov": {"base_url": "http://x/v1", "context_window": 8192, "context_window_cap": 16384}})

        assert discover_context_window("prov/any").max_input == 8192
        assert "context_window_cap" not in _user_providers["prov"]
        assert any("ignored" in r.getMessage() for r in caplog.records)

    def test_schema_no_longer_accepts_the_key(self) -> None:
        with pytest.raises(ValidationError):
            ProviderEndpoint.model_validate({"base_url": "http://x/v1", "context_window_cap": 16384})


class TestPerModelContextWindow:
    """Per-model context_window resolution (finest granularity wins)."""

    def teardown_method(self) -> None:
        set_user_providers({})

    def test_per_model_wins_over_provider_level(self) -> None:
        self._set({"context_window": 32768, "models": {"big": {"context_window": 200000}}})
        assert discover_context_window("prov/big").max_input == 200000
        assert discover_context_window("prov/other").max_input == 32768

    def test_per_model_without_provider_level(self) -> None:
        self._set({"models": {"big": {"context_window": 131072}}})
        assert discover_context_window("prov/big").max_input == 131072
        cw = discover_context_window("prov/other", fallback_max_input=4096, fallback_max_output=4096)
        assert cw.max_input == 4096

    def test_deprecated_provider_cap_still_honored(self) -> None:
        self._set({"context_window_cap": 16384})
        assert discover_context_window("prov/any").max_input == 16384

    def test_new_provider_level_wins_over_deprecated(self) -> None:
        self._set({"context_window": 8192, "context_window_cap": 16384})
        assert discover_context_window("prov/any").max_input == 8192

    def _set(self, provider_cfg: dict) -> None:
        set_user_providers({"prov": {"base_url": "http://x/v1", **provider_cfg}})


class TestUserProviderOverrideBeatsDiscovery:
    """Explicit [providers.<name>] config beats auto-discovery (Ollama / catalog).

    Regression: the Ollama live probe used to run first and shadow any
    [providers.ollama].context_window override, so doctor reported the
    auto-discovered value instead of the configured one.
    """

    def teardown_method(self) -> None:
        set_user_providers({})
        patch.stopall()

    def test_override_beats_ollama_probe(self) -> None:
        set_user_providers({"ollama": {"context_window": 65536}})
        with patch("kompend.llm.context_window._query_ollama_num_ctx", return_value=131072):
            cw = discover_context_window("ollama/qwen3")
        assert cw.max_input == 65536
        assert cw.max_output == 65536
        assert cw.source == ContextSource.USER_PROVIDER

    def test_override_beats_catalog(self) -> None:
        set_user_providers({"openai": {"context_window": 40000}})
        with patch("kompend.llm.context_window.resolve_model_limits", return_value=(200000, 100000)):
            cw = discover_context_window("openai/gpt-5.2")
        assert cw.max_input == 40000
        assert cw.source == ContextSource.USER_PROVIDER

    def test_no_override_still_uses_ollama_probe(self) -> None:
        with patch("kompend.llm.context_window._query_ollama_num_ctx", return_value=131072):
            cw = discover_context_window("ollama/qwen3")
        assert cw.max_input == 131072
        assert cw.source == ContextSource.OLLAMA


class TestAnswerReserve:
    """The planners' answer room is derived from the window, never configured."""

    def test_reserve_is_a_quarter_of_the_window(self) -> None:
        assert answer_reserve_tokens(16_384) == 4096

    def test_reserve_has_a_floor(self) -> None:
        assert answer_reserve_tokens(1024) == 512

    def test_reserve_has_a_ceiling(self) -> None:
        assert answer_reserve_tokens(1_000_000) == 8192

    def test_input_budget_subtracts_the_reserve_and_extra_overhead(self) -> None:
        cw = ContextWindow(max_input=32_768, max_output=32_768, source=ContextSource.OLLAMA)
        assert cw.answer_reserve == 8192
        assert cw.input_budget() == 24_576
        assert cw.input_budget(1024) == 23_552

    def test_input_budget_never_goes_below_one(self) -> None:
        cw = ContextWindow(max_input=600, max_output=600, source=ContextSource.OLLAMA)
        assert cw.input_budget(10_000) >= 1


class TestServedWindow:
    """A configured window above the server's slot stops the run.

    llama.cpp answers ``GET /v1/models`` with ``meta.n_ctx`` - the slot it
    loaded - and rejects anything above it with 400 "prompt of N tokens fills
    the context" (run 191e31e6: config 64 000, server 4 096, 36 656-token
    prompts rejected one after another). The operator sets the configured
    window on purpose, so a server that serves less is an impossible
    configuration: the run aborts with both numbers and the fix instead of
    silently sizing every request down.
    """

    def teardown_method(self) -> None:
        set_user_providers({})
        patch.stopall()

    def test_a_configured_window_above_the_served_one_fails_the_run(self) -> None:
        set_user_providers({"served": {"base_url": "http://127.0.0.1:9/v1", "context_window": 64000}})
        with (
            patch("kompend.llm.context_window._query_served_num_ctx", return_value=4096),
            pytest.raises(LLMConfigurationError) as excinfo,
        ):
            discover_context_window("served/demo")

        message = str(excinfo.value)
        assert "serves demo with a 4096-token context window" in message
        assert "but [providers.served].context_window is 64000" in message
        assert "Decrease [providers.served].context_window to 4096 or less" in message
        assert "restart the server with a larger slot" in message

    def test_a_served_window_is_adopted_when_none_is_configured(self) -> None:
        set_user_providers({"served": {"base_url": "http://127.0.0.1:9/v1"}})
        with patch("kompend.llm.context_window._query_served_num_ctx", return_value=4096):
            cw = discover_context_window("served/demo")

        assert (cw.max_input, cw.max_output) == (4096, 4096)
        assert cw.source == ContextSource.SERVER

    def test_a_larger_served_window_never_raises_the_configured_one(self) -> None:
        set_user_providers({"served": {"base_url": "http://127.0.0.1:9/v1", "context_window": 64000}})
        with patch("kompend.llm.context_window._query_served_num_ctx", return_value=131072):
            cw = discover_context_window("served/demo")

        assert cw.max_input == 64000
        assert cw.source == ContextSource.USER_PROVIDER

    def test_an_unreachable_server_keeps_the_configured_window(self) -> None:
        set_user_providers({"served": {"base_url": "http://127.0.0.1:9/v1", "context_window": 64000}})
        with patch("kompend.llm.context_window._query_served_num_ctx", return_value=None):
            cw = discover_context_window("served/demo")

        assert cw.max_input == 64000
        assert cw.source == ContextSource.USER_PROVIDER

    def test_the_probe_reads_n_ctx_not_the_training_window(self) -> None:
        response = MagicMock()
        response.json.return_value = {"data": [{"id": "demo", "meta": {"n_ctx": 4096, "n_ctx_train": 262144}}]}
        with patch("kompend.llm.context_window.httpx.get", return_value=response):
            served = _query_served_num_ctx("http://probe-n-ctx/v1", "demo", None)

        assert served == 4096
