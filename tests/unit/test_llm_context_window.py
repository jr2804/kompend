"""Tests for native-profile context-window resolution."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from pydantic import ValidationError
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile

from kompend.core.config._configs import ProviderEndpoint
from kompend.core.config.models.llm import LLMConfig
from kompend.llm.context_window import (
    ContextSource,
    ContextWindow,
    _coerce_context_window_cap,
    answer_reserve_tokens,
    discover_context_window,
)
from kompend.llm.providers import set_provider_configs


class TestCoerceContextWindowCap:
    def test_int_passthrough(self) -> None:
        assert _coerce_context_window_cap(65536) == 65536
        assert _coerce_context_window_cap(0) == 0

    def test_numeric_string_coerces(self) -> None:
        assert _coerce_context_window_cap("128000") == 128000

    def test_none_empty_and_placeholder_return_none(self) -> None:
        assert _coerce_context_window_cap(None) is None
        assert _coerce_context_window_cap("${KOMP_LLM_CONTEXT_WINDOW}") is None
        assert _coerce_context_window_cap("   ") is None
        assert _coerce_context_window_cap("abc") is None


class TestDiscoverContextWindow:
    def test_native_profile_window(self) -> None:
        cw = discover_context_window("typesafe/jev-latest")
        assert cw.max_input == 32000
        assert cw.source == ContextSource.MODEL_PROFILE

    def test_fallback_for_unknown_profile_model(self) -> None:
        cw = discover_context_window(TestModel(), fallback_max_input=64000, fallback_max_output=32000)
        assert (cw.max_input, cw.max_output) == (64000, 32000)
        assert cw.source == ContextSource.FALLBACK

    def test_missing_window_without_fallback_raises(self) -> None:
        with pytest.raises(LookupError, match="Context window unknown"):
            discover_context_window(TestModel())

    def test_cap_clamps_int_and_string(self) -> None:
        built = _test_model_with_window(100_000)
        assert discover_context_window(built, context_window_cap=30000).max_input == 30000
        cw = discover_context_window(built, context_window_cap="30000", fallback_max_output=50000)
        assert (cw.max_input, cw.max_output) == (30000, 30000)

    def test_unexpanded_env_placeholder_cap_ignored(self) -> None:
        built = _test_model_with_window(100_000)
        cw = discover_context_window(built, context_window_cap="${MISSING_VAR}", fallback_max_output=50000)
        assert (cw.max_input, cw.max_output) == (100000, 50000)

    def test_content_window_travels_with_the_window(self) -> None:
        built = _test_model_with_window(64_000)
        cw = discover_context_window(built, llm_config=LLMConfig(content_window_tokens=16000))
        assert cw.content_window_tokens == 16000
        cw2 = discover_context_window(built)
        assert cw2.content_window_tokens is None


class TestConfiguredProviderWindow:
    def test_provider_level_window(self) -> None:
        set_provider_configs({"prov": {"base_url": "http://x/v1", "context_window": 32768}})
        cw = discover_context_window("prov/any")
        assert cw.max_input == 32768
        assert cw.source == ContextSource.USER_PROVIDER

    def test_per_model_wins_over_provider_level(self) -> None:
        set_provider_configs({"prov": {"base_url": "http://x/v1", "context_window": 32768, "models": {"big": {"context_window": 200000}}}})
        assert discover_context_window("prov/big").max_input == 200000
        assert discover_context_window("prov/other").max_input == 32768

    def test_override_only_block_wins_over_native_profile(self) -> None:
        set_provider_configs({"openai": {"context_window": 40000}})
        cw = discover_context_window("openai/gpt-5.2")
        assert cw.max_input == 40000
        assert cw.source == ContextSource.USER_PROVIDER

    def test_deprecated_cap_key_migrates_on_registration(self) -> None:
        raw = set_provider_configs({"prov": {"base_url": "http://x/v1", "context_window_cap": 16384}})
        assert raw["prov"]["context_window"] == 16384
        assert "context_window_cap" not in raw["prov"]
        assert discover_context_window("prov/any").max_input == 16384

    def test_canonical_key_wins_over_deprecated(self) -> None:
        raw = set_provider_configs({"prov": {"base_url": "http://x/v1", "context_window": 8192, "context_window_cap": 16384}})
        assert raw["prov"]["context_window"] == 8192
        assert "context_window_cap" not in raw["prov"]

    def test_schema_no_longer_accepts_the_deprecated_key(self) -> None:
        with pytest.raises(ValidationError):
            ProviderEndpoint.model_validate({"base_url": "http://x/v1", "context_window_cap": 16384})


class TestAnswerReserve:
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


@pytest.fixture(autouse=True)
def _reset_providers(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    yield
    set_provider_configs({})


def _test_model_with_window(window: int) -> TestModel:
    model = TestModel()
    profile = dict(model.profile)
    profile["context_window"] = window

    model.profile = ModelProfile(**profile)
    return model
