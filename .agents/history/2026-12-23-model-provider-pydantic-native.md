# Plan: Replace kompend's model/provider layer with pydantic-ai-native functionality

Status: plan only (dependency bump + uv sync already applied in the working tree; no refactor code committed).
Authoritative references:

- <https://pydantic.dev/docs/ai/models/overview/>
- <https://pydantic.dev/docs/ai/models/compatible-apis/> ("Other endpoints", `OpenAICompatibleProvider`)
- <https://pydantic.dev/docs/ai/models/decision/> and `/models/system-one/`
- <https://pydantic.dev/docs/ai/core-concepts/agent-spec/> ("Models with a configured provider")

## 1. Why kompend duplicated pydantic-ai

kompend's model/provider layer grew around three false premises and one wrapper bug:

1. **Custom protocol enum instead of pydantic-ai's `<prefix>:<model>` model strings.**
   `LlmApiType` allows only `openai-chat`, `openai-responses`, `anthropic`, so Google (`google:`, `google-cloud:`, `google-interactions:`, `google-decisions:`, `GoogleModel`, `GoogleProvider`) was rejected even though `pydantic-ai-slim[google]` is already a core dependency in `pyproject.toml`. That was an artificial limit of kompend's enum, not of pydantic-ai.
2. **Two model factories chosen by call site (`build_model` vs `build_decision_model`).**
   `KompendModel` subclasses bare `pydantic_ai.models.Model` and does not forward `prepare_request` / `customize_request_parameters` / `profile` / `context_window` (contrast pydantic-ai's `WrapperModel`, which forwards all of them). `TypeSafeModel` overrides `prepare_request` to turn `output_type` into SystemOne questions, so wrapping `TypeSafeModel` in `KompendModel` breaks decision requests. The workaround was `AgentSpec.model_builder=build_decision_model` on decision agents to bypass `KompendModel` and `FallbackModel`. Consequences:
   - protocol decided by the agent class, not by configuration;
   - the same model string resolves to two different endpoints depending on caller (root cause of the broken `[providers.opencode-go]` block);
   - `api_key` `${VAR}` env-refs resolved in `build_model` but not in `build_decision_model`;
   - `[decision].model` restricted to SystemOne even though pydantic-ai 2.83 has five native decision model families (`typesafe:`, `system-one:`, `openai-decisions:`, `google-decisions:`, `openrouter-decisions:`) and harness 0.83 `RelevanceCompaction` explicitly accepts "a decision model or any model that supports structured output".
3. **Custom catalogue and window discovery duplicated by `Model.profile` + bundled `genai-prices`.**
   `catalog.py` + `llmdb` downloads a 7 MB `models.dev` payload, caches it, drops per-model `provider.api` on import, and `context_window.py` runs a 6-tier chain with live `ollama.show()` / `/models` HTTP probes. pydantic-ai's `Model.profile` already merges provider profiles and the **locally shipped** `genai-prices` snapshot (`lookup_context_window` matches on `base_url`, then provider name) and exposes `model.context_window`. Harness `pydantic_ai_harness.compaction.resolve_context_window(model)` reads `model.context_window` (unwrapping `WrapperModel` and `FallbackModel`) with `genai-prices` fallback.
4. **Wrapper-based concerns instead of pydantic-ai `Capabilities` / `Hooks`.**
   Because `KompendModel` is a model subclass, it cannot safely wrap decision models and needed a separate `after_model_request` repair hook anyway (`make_response_repair_hook`) for streamed responses. pydantic-ai capabilities (`Hooks`, `AbstractCapability`) run at the agent level around the real model — no `Model` subclass needed, `prepare_request` and `profile` untouched.

## 2. Dependency bump (applied per user approval)

Changed `pyproject.toml`:

- `pydantic-ai-slim[...]>=2.83.0` (core and dev `pydantic-ai-slim[logfire]>=2.83.0`)
- `pydantic-ai-harness[acp]>=0.83.0` (harness pins `pydantic-ai-slim==<same version>`)
- `[tool.uv] constraint-dependencies = ["agent-client-protocol>=1.2.0rc1,<1.3"]` (harness `0.82+` requires `agent-client-protocol>=1.2.0rc1`, a prerelease; once stable `1.2.0` ships, pin `agent-client-protocol>=1.2.0,<1.3` in normal dependencies and drop the prerelease constraint).

`uv.lock` updated and `.venv` synced:

- `pydantic-ai-slim 2.77.0 -> 2.83.0`, `pydantic-graph 2.77.0 -> 2.83.0`, `pydantic-ai-harness 0.77.0 -> 0.83.0`
- `genai-prices 0.3.0 -> 0.4.1`, `openai 3.65.0 -> 3.75.0`, `agent-client-protocol 0.11.1 -> 1.2.0rc1`
- `fastmcp-slim` and `fastmcp-tasks` resolved `4.2.7 -> 4.2.5` (pulled by `pydantic-ai-slim` mcp extras; satisfies `pyproject.toml`'s `>=4.2.3`).
- `pydantic` 2.14.4, `pydantic-core` 2.50.5, `pydantic-settings` 2.16.4, `pydantic-ai-rlm` 0.1.2 were already at latest PyPI releases.

Current baseline state (must be repaired in Phase 0 before refactor phases):

- `mise run typecheck` fails with **93 diagnostics**, all from the bump:
  - 54 in `src/kompend/agents/context_manager.py`
  - 31 in `tests/unit/test_context_manager_capability.py`
  - 5 in `tests/unit/test_kompend_agent_base.py`
  - 2 in `src/kompend/agents/base/context.py`
  - 1 warning in `src/kompend/acp/provider_wire.py` (`schema.ProviderInfo(id=...)` discarded; renamed `provider_id`)
- All 117 unit-test collection errors trace to **one import**: `from pydantic_ai_harness.compaction import CompactionStrategy` in `src/kompend/agents/base/context.py` (and `context_manager.py` imports). Nothing else fails to import on pydantic-ai 2.83 / ACP 1.2rc1.

## 3. Verified pydantic-ai 2.83 APIs and live-test results

All items below were executed or read directly in `.venv` on 2.83.0:

| kompend today | pydantic-ai 2.83 native | Live verification / caveat |
|---|---|---|
| `build_model` native branch (`infer_provider_class` + `infer_model`) | Keep `infer_model` (`pydantic_ai.models`); `parse_model_id` splits on first `:` | `parse_model_id('ollama:qwen3:latest') -> ('ollama', 'qwen3:latest')` |
| `_build_catalog` (`OpenAIProvider` + forced `/v1` + `_catalog_api_key`) + `catalog.py` + `llmdb` | `infer_model` for built-in providers; `OpenAICompatibleProvider(name, base_url, api_key, profile=...)` for custom OpenAI-compatible endpoints | Docs explicitly say use `OpenAICompatibleProvider`, not `OpenAIProvider`, for non-OpenAI mirrors (`OpenAIProvider` assumes OpenAI's own features). Family profiles resolved from `vendor/model` name |
| `OpenAIChatModel` with `base_url` on Anthropic/Google endpoints (`api_type` 3 values) | `anthropic:` (`AnthropicModel`), `google:` (`GoogleModel`), `system-one:` (`SystemOneModel`), `openai-decisions:`, `google-decisions:`, `openrouter-decisions:`, `typesafe:` (`TypeSafeModel`) | Verified: `google:gemini-3.5-flash` -> `GoogleModel`, `context_window=1_000_000`, `supports_image_input=True`, `supports_thinking=True` |
| `build_decision_model` via `typesafe_sdk.AsyncTypeSafeClient(compression=False)` + `_decision_base_url` stripping | `system-one:<model>` -> `SystemOneModel` + `SystemOneProvider(base_url=..., api_key=...)` (plain `httpx2`, no zstd compression) | URL rule: `base_url + '/systemone'` if ends with `/v1` else `base_url + '/v1/systemone'`. `https://opencode.ai/inference/systemone` works with no URL trimming. `typesafe:` still uses `TypeSafeModel` for official Jev |
| Hardcoded `TypeSafeModel.max_choice_options` in `diagnostics/decision.py` | `DecisionModel` base (`pydantic_ai.models.decision`) class attrs / `profile` (`decision_max_choice_options`, `decision_max_score_levels`, `decision_requires_instructions`) | Read limits off `isinstance(model, DecisionModel)`; for non-decision models validate structured-output support instead |
| `requires_output_ceiling` + `ceiling_model_settings` + `output_ceiling` + `model_max_output` + `check_output_ceiling` (Anthropic `max_tokens`) | `AnthropicModel.default_max_tokens` + `cap_max_tokens` (profile `anthropic_max_output_tokens`) | Verified `AnthropicModel('claude-sonnet-5').profile['anthropic_max_output_tokens'] == 128000`, `context_window == 1_000_000`; default `max_tokens` is model max output (streams above ~21k tokens), not 4096 |
| `reasoning.py` (`ReasoningBackend`, `_LADDERS`, `detect_backend` by class name, `render_wire` setting `openai_reasoning_effort`, `chat_template_kwargs`, `think`) | `ModelSettings(thinking=...)` (`ThinkingLevel`: `False`, `'minimal'`, `'low'`, `'medium'`, `'high'`, `'xhigh'`, `'max'`) or `Thinking(effort=...)` capability; `Model.settings` / `Agent(model_settings=...)` | pydantic-ai maps `'max'`->`'xhigh'` on OpenAI models lacking `'max'`, respects `supports_thinking`/`thinking_always_enabled`, and `OllamaProvider` already supplies family profiles (`qwen`, `deepseek`, `llama`, `gemma`, `glm`, `kimi`, ...) with `openai_chat_thinking_field='reasoning'`. `thinking_budget_fraction` is already dead code (only used by its own test) |
| `model_supports_vision` (`llmdb` + `ollama.show()`), `resolve_model_limits` (`llmdb`) | `model.profile.get('supports_image_input')`, `supports_tools`, `supports_json_schema_output`; `model.context_window`; `model.model_id`, `model.model_name`, `model.system` | Caveat: for models unknown to `genai-prices` and non-family profiles (e.g. `hy4-flash` on a custom endpoint), `model.context_window` is `None` unless `context_window` is passed via `profile={'context_window': N}`. Verified `OpenAICompatibleProvider(..., profile={'context_window': 262144})` -> `mc.context_window == 262144` |
| `max_connections` via `effective_workers` worker clipping | `ConcurrencyLimitedModel(model, limiter=N)` (`pydantic_ai.models.concurrency`) | Wraps via `WrapperModel` (forwards `context_window` and `profile`), limits actual concurrent LLM calls instead of whole pipeline workers |
| `breaker.py` (weakref-keyed breaker on `UsageTracker`), `http_client.py` (tenacity transport — dead code in `src`), `errors.py` status walks + quota markers | `RetryOnModelErrors(retry_on=..., max_attempts=..., initial_delay=..., max_delay=...)` + `TRANSIENT_MODEL_ERRORS`, `ModelFallback(*models, fallback_on=..., sticky=True)` (`pydantic_ai.capabilities`, preferred in docs over raw `FallbackModel` for agents), `ModelSettings(max_retries=...)` (forwards to Stainless SDKs OpenAI/Anthropic/Groq) | pydantic-ai normalizes provider SDK errors into `ModelQuotaExceededError` vs `ModelRateLimitError` (dead allowance vs throttle), `ModelOverloadedError`, `ModelUnavailableError`, `ModelServerError`, `ModelConnectionError`, `ModelEmptyResponseError` |
| `is_context_overflow` string markers in `overflow.py` | `ModelContextWindowExceededError` (+ keep small llama.cpp phrase fallback) | **Live-test caveat**: pydantic-ai maps `"maximum context length..."` -> `ModelContextWindowExceededError`, **but** llama.cpp's `"exceeds the available context size"` and `"prompt of ... fills the context"` map to `ModelRequestRejectedError`. Keep a ~15-line fallback for those two phrases |
| `KompendModel(Model)` wrapper for usage, debug, reasoning, JSON repair, blank-answer resample | `AbstractCapability` / `Hooks` (`before_model_request`, `after_model_request`, `wrap_model_request`) + `Instrumentation` (logfire) | No `Model` subclass -> `model.prepare_request`, `customize_request_parameters`, `profile`, `context_window` all native. Keep blank-structured-answer guard (measured local-4-bit behavior, distinct from pydantic-ai's transport-level `ModelEmptyResponseError`) and JSON repair as hook logic; skip structured-repair/empty-answer rules for `DecisionModel` instances |
| `_KNOWN_EMBEDDING_PROVIDERS` frozenset + `to_pydantic_ai_embedding_string` + special-case `build_embedder` | `pydantic_ai.embeddings.infer_embedding_model(name, provider_factory=...)` + `Embedder` | Current whitelist omits installed `voyageai`, `sentence-transformers`, and custom endpoints |

### Why we do NOT use `ModelSpec` for credentials directly

`model_from_spec` (`pydantic_ai.agent.spec`) and `ModelSpec` exist and work for `OpenAICompatible`, `anthropic`, `SystemOne` (verified live), **but** `ProviderSpec` rejects literal `api_key` values (`UserError`: secrets must be `{'env': 'VAR'}`) and `ModelSpec` has only `name` and `provider` fields (no `profile`/`settings`/`context_window`). kompend allows literal `api_key` in user TOML and forbids mutating `os.environ`. Therefore kompend builds native `Provider` instances via their public constructors (`OpenAICompatibleProvider`, `AnthropicProvider`, `GoogleProvider`, `SystemOneProvider`, ...) and builds models with `infer_model` (or direct `Model` subclass ctor with `provider=`, `profile=`, `settings=`). `ModelSpec` is not needed at all.

## 4. Target configuration design (no `<provider>-<subprovider>` aliases)

### Model strings

- Canonical input form: pydantic-ai `<prefix>:<model>` (`openai:gpt-5.6`, `openai-chat:hy4-flash`, `anthropic:claude-sonnet-5`, `google:gemini-3.5-flash`, `system-one:...`, `typesafe:...`, `openrouter:...`).
- Backward compatibility for `provider/model` (`ollama/llama3`, `opencode-go/hy4-flash`): one ~20-line normalizer converts legacy `provider/rest` (when `/` precedes `:`) to `(provider, rest)`; `[providers.<provider>]` config then resolves endpoint + protocol. For native prefixes (`ollama/qwen3` with no `[providers.ollama]` `base_url`), maps to `ollama:qwen3`.
- Everywhere else use `model.model_name`, `model.system`, `model.model_id` or `pydantic_ai.models.parse_model_id` — delete `provider_id_of`/`model_slug` (`model_id.py` shrinks to the single normalizer or moves into `models.py`).

### `api_type` and `[providers.<name>.models."<model>"]` overrides

Extend `LlmApiType` (`StrEnum`, satisfying the enum rule) to pydantic-ai model-class prefixes supported by custom endpoints:
`openai-chat` (default), `openai-responses`, `anthropic`, `google`, `system-one`, `typesafe`, `openai-decisions`, `google-decisions`.

`ProviderModelConfig` fields (replacing stale scope):

- `context_window: int | None` (goes into `profile={'context_window': ...}`)
- `base_url: str | None` (per-model endpoint URL under the provider's default key)
- `api_key: str | None` (optional per-model key override; `${VAR}` env-ref supported everywhere via shared `_resolve_env_ref`)
- `api_type: LlmApiType | None` (per-model protocol/model-class prefix; `None` = provider default)
- `profile: dict[str, Any] | None` — passed verbatim to pydantic-ai `profile=` (native `ModelProfile` partial overrides: `supports_json_schema_output`, `supports_thinking`, `supports_image_input`, `context_window`, etc.). This replaces `explicit_reasoning_effort` for non-standard servers; keep `explicit_reasoning_effort` temporarily mapped to native `ModelSettings` (`openai_reasoning_effort` / `thinking`) or fold into `profile`/`settings` with migration and delete per DOX "delete over explain" (decide in Phase 1; recommended: migrate to `settings` / `profile` and delete legacy keys rather than keeping deprecation shims).
- `max_connections` stays on `ProviderEndpoint`, now implemented by `ConcurrencyLimitedModel` (`effective_workers` deleted).

Example resolving `opencode-go` multi-endpoint cleanly with one provider name and one key:

~~~toml
[providers.opencode-go]
base_url = "https://opencode.ai/inference/go/openai/v1"
api_key = "${OPENCODE_API_KEY}"

[providers.opencode-go.models."qwen3.8-flash"]
api_type = "anthropic"
base_url = "https://opencode.ai/inference/go/anthropic"   # Anthropic SDK appends /v1/messages

[providers.opencode-go.models."jev-1.16"]
api_type = "system-one"
base_url = "https://opencode.ai/inference/systemone"      # SystemOneModel handles /v1 itself
~~~

Usage:

- `[compile.llm] default_model = "opencode-go/hy4-flash"` or native `"openai-chat:hy4-flash"` via provider config
- `[decision] model = "opencode-go/jev-1.16"` (built by `build_model` -> `SystemOneModel`!)
- Google without env vars (native provider override blocks must forward credentials — fix current `_build_native` ignoring `api_key`/`base_url` in `[providers.<name>]`):

~~~toml
[providers.google]
api_key = "${GOOGLE_API_KEY}"   # or literal

[compile.llm]
default_model = "google:gemini-3.5-flash"
~~~

## 5. Single `build_model` design (no second factory, no global mutable registry)

`build_decision_model` is deleted. `AgentSpec.model_builder`, `KompendAgentBase.model_builder`, and all `model_builder=` arguments in `decision.py`, `traversal.py`, `decision_probe.py` are deleted; `_resolve_compaction_judge` in `src/kompend/agents/base/context.py` uses `build_model`. (`compaction.judge` on a `DecisionModel` or a structured-output chat model both work with harness 0.83 `RelevanceCompaction`.)

State management (respects `CHECKS.md` "no module-level mutable singletons"):

- Delete `_user_providers` module-global dict, `set_user_providers`, and the side effect in `src/kompend/core/config/engine/_precedence.py` (`set_user_providers(...)`).
- Replace with an explicit `providers: Mapping[str, ProviderEndpoint] | None = None` parameter on `build_model` defaulting to a `ContextVar` holding the resolved `providers` mapping set by `resolve_config()` — avoids call-order fragility and passes checker rules ("a `ContextVar` for a genuinely cross-thread switch" is explicitly allowed by `CHECKS.md`). Cache `Model` instances on an object created and passed (or a `ContextVar`-scoped cache) keyed by `(model_ref, resolved provider config tuple)` so repeated `build_model` calls share provider/HTTP clients safely and close them with the agent/model context lifecycle (pydantic-ai providers close their HTTP client on `__aexit__`; verify `KompendAgentBase` closes agents/models).

Resolution flow in `build_model` (single function, ~60 lines + provider factory ~70 lines in `src/kompend/llm/providers.py`):

1. Normalise `model_ref` -> `(provider_id, model_name, explicit_prefix)`:
   - native `<prefix>:<model>` (`:` before `/` or no `/`): `prefix` is a pydantic-ai model-class prefix; if `prefix` also has a `[providers.<prefix>]` block with `base_url`/`api_key` overrides, apply them; otherwise call `infer_model` (default `infer_provider` or `ollama` default `base_url='http://127.0.0.1:11434/v1'` when `OLLAMA_BASE_URL` unset).
   - `<provider>/<model>`: look up `providers.get(provider_id)`:
     - has `base_url` (custom endpoint): resolve per-model `(api_type, base_url, api_key, context_window, profile)` -> build native `Provider` via `providers.py` factory -> build native model (`infer_model(f"{api_type}:{model_name}", provider_factory=lambda _: provider)` or direct model class ctor when `profile`/`settings` overrides are present, passing `profile` on `OpenAICompatibleProvider` or `Model(profile=...)` so `context_window` lands on `model.context_window`).
     - not configured (or override-only block without `base_url`): treat as native `provider:model` -> `infer_model(f"{provider_id}:{model_name}", provider_factory=...)` with configured `api_key`/`base_url`/`context_window` overrides forwarded to the native `Provider` constructor.
2. Apply `ModelSettings` natively (`thinking` from `compile.llm.reasoning_effort`: `none` -> `False`, `default`/`None` -> omit, other levels pass through directly — they already match `ThinkingLevel`). Pass via `Model(settings=...)` or `Agent(model_settings=...)`, not a model wrapper.
3. Ollama `num_ctx`: **never call `ollama.show()` / `ollama.ps()` synchronously inside `build_model`**. Use configured `context_window` as `extra_body={'options': {'num_ctx': ...}}` when explicitly set (or cached pipeline-init discovery); live Ollama probes belong only in doctor/pipeline-init discovery, cached once per process.

## 6. Phased implementation plan

Each phase ends with a green, committable tree. Do not commit or push without user approval.

### Phase 0 — Repair the dependency-bump baseline (harness 0.83 compaction + ACP 1.2)

Required because the working tree already runs pydantic-ai 2.83.0 / harness 0.83.0.

Files and exact migrations (from harness 0.83 source and `pydantic_ai.capabilities` inspection):

1. `src/kompend/agents/base/context.py`:
   - Remove `CompactionStrategy` import (removed). Strategies are `AbstractCapability` instances with `compact_history(ctx, request)`.
   - `SupportsFocus` removed: focus travels on `CompactionRequest.focus` (`pydantic_ai.capabilities.CompactionRequest` fields: `reason`, `messages`, `conversation_request`, `focus`, `capabilities`, `fallback`); results use `CompactionResult` (`messages`, `part`, `handler`, `usage`, `kept_from`, `metadata`).
   - `_resolve_compaction_judge`: switch to `build_model` in Phase 1 (in Phase 0 keep `build_decision_model` to avoid scope mix; `RelevanceCompaction(model=...)` accepts any model).
   - `resolve_compact_on_request`: `CompactOnRequest()` no longer takes `strategy=`; it schedules compaction through the attached compaction capabilities (`compact_history` hooks). Return `CompactOnRequest()` directly when `agent.compact_on_request and capability is not None`.
2. `src/kompend/agents/context_manager.py` (1886 lines -> target ~550–700 lines, closer to the >350-line file target):
   - Replace private-method subclasses (`_GuardedSlidingCompaction`, `_GuardedRelevanceCompaction`, `_PinningFallbackCompaction`, `GrowthGatedCompaction` subclassing `TieredCompaction` and overriding `_target`/`_summarize`/`compact`/`with_focus`) with **composition of harness 0.83 capabilities**:
     - `TieredCompaction(tiers=[...], target_tokens=..., target_fraction=..., context_window=..., fallback_context_window=...)` — constructor now takes `tiers` of `AbstractCapability` and public `target_tokens`/`target_fraction`/`context_window`/`fallback_context_window` parameters.
     - `SlidingWindowCompaction(keep_tokens=..., keep_messages=..., preserve_first_user_message=True)` — `max_fraction`/`max_messages`/`context_window` kwargs removed; compute `keep_tokens` from window budget.
     - `RelevanceCompaction(model, summarizer=..., keep_tokens=..., target_tokens=...)` — positional `model` is required; no `_target`/`_summarize` overrides.
     - `FallbackCompaction(fallback_chain=[...], fallback_on=(ModelAPIError, FallbackExceptionGroup, UnexpectedModelBehavior))` — `fallback_chain` keyword instead of `.compact()`.
     - Growth gate: one small `AbstractCapability` implementing `compact_history` (tracks baseline tokens on `self` per run instance, delegates via `compact_now` or invokes inner strategy's `compact_history`) — no subclassing `TieredCompaction`.
     - Use `pydantic_ai_harness.compaction.resolve_context_window(model)` and `estimate_context_tokens` (already exported and working).
3. `src/kompend/acp/provider_wire.py`:
   - `schema.ProviderInfo(id=...)` -> `schema.ProviderInfo(provider_id=...)` (also resolves `ty` warning).
   - Check `LlmApiType` values in `src/kompend/acp/provider_store.py` against ACP 1.2 `supported` literals (`'anthropic'`, `'openai'`, `'azure'`, `'vertex'`, `'bedrock'`, plus `str`).
4. Tests: update `tests/unit/test_context_manager_capability.py`, `tests/unit/test_kompend_agent_base.py` (assert on public fields `target_tokens`/`keep_tokens`/`keep_messages` and `compact_history` behavior rather than removed `.max_fraction` / `.strategy` attributes). Run ACP test files (`tests/unit/test_acp_model_selection.py`, `test_acp_provider_wire.py`, `test_acp_session_caching.py`, etc. — pass explicit file paths, not `-k` over whole directory while collection is broken) and MCP tests (`test_mcp*.py`) to catch `agent-client-protocol 1.2.0rc1` / `fastmcp-slim 4.2.5` runtime changes.
5. Gate: `mise run typecheck`, `mise run lint`, T0/T1 pytest green.

### Phase 1 — Unified native builder, config schema, provider factory, embeddings

Files:

- `src/kompend/core/config/enums.py`: extend `LlmApiType` with `google`, `system-one`, `typesafe`, `openai-decisions`, `google-decisions` (keep `openai-chat`, `openai-responses`, `anthropic` values unchanged).
- `src/kompend/core/config/models/llm.py`:
  - `ProviderModelConfig`: add `base_url`, `api_key`, `api_type: LlmApiType | None = None`; keep `context_window`, `explicit_reasoning_effort` (mapped to native settings in `models.py`).
  - `ProviderEndpoint`: keep `base_url`, `api_key`, `api_type`, `context_window`, `models`, `max_connections`; docstring examples updated to multi-endpoint + Google + `system-one`.
- `src/kompend/core/config/engine/_precedence.py`: remove `set_user_providers` side effect import/call; set active provider mapping via `ContextVar` (or pass explicit config).
- `src/kompend/llm/user_providers.py` (175 lines): **delete**. `max_connections` moves to `ConcurrencyLimitedModel`; remove `_migrate_deprecated_provider_keys` (`context_window_cap`) per DOX delete-over-explain (update tests referencing `context_window_cap` migration). Also remove `effective_workers` call sites that clip `compile.workers` (or keep worker sizing untouched if `effective_workers` is part of `compile.workers` config contract — grep `effective_workers` first and only remove where replaced by `ConcurrencyLimitedModel`).
- `src/kompend/llm/providers.py` (new, ~90 lines): pure factory building native `pydantic_ai.providers.Provider` from resolved `(name, base_url, api_key, api_type)`:
  - `openai-chat` / `openai-responses` -> `OpenAICompatibleProvider(name, base_url=..., api_key=..., profile=...)` (**not** `OpenAIProvider`)
  - `anthropic` -> `AnthropicProvider(base_url=..., api_key=...)` (`base_url` without `/v1`)
  - `google` -> `GoogleProvider(base_url=..., api_key=...)`
  - `system-one` -> `SystemOneProvider(base_url=..., api_key=...)` (`compression` hack gone)
  - `typesafe` -> `TypeSafeProvider(base_url=..., api_key=...)` (or default `infer_provider` for official `typesafe:`)
  - shared `_resolve_env_ref` for `${VAR}` on **all** protocols including decision; `api_key` for native providers (incl. `google`) forwarded from override-only `[providers.<name>]` blocks.
- `src/kompend/llm/models.py` (659 -> ~110 lines):
  - Single `build_model(model_ref: str, *, llm_cfg: LLMConfig | None = None) -> Model` (or equivalent signature used by `agents/base/models.py`).
  - Delete `build_decision_model`, `_decision_base_url`, `_is_systemone_provider`, `_registered_user_providers`, `_build_catalog`, `_normalize_base_url`, `_catalog_api_key`, `resolve_model_limits` (`llmdb`), `is_known_provider` (replace doctor usage with `infer_provider_class` / configured check), `requires_output_ceiling`.
  - Move `_query_ollama_num_ctx` to `src/kompend/diagnostics/providers.py` (Ollama-specific inspection belongs with the other `ollama.ps()`/`nvidia-smi` checks — not in `build_model`).
  - `model_supports_vision`: read `model.profile.get('supports_image_input')` on built model; keep cached `ollama.show()` fallback only in `resolve_vlm_model` for unprofiled local Ollama models (cached once per model string, never in `build_model`).
- Delete `src/kompend/llm/catalog.py` (231) and `src/kompend/diagnostics/providers.py::check_catalogue` + its registration in `diagnostics/runner.py` here so `llmdb` can be removed right away (`uv remove llmdb`). No `~/.cache/kompend/models.json` writes (leave existing user cache file on disk untouched).
- Agent call sites: delete `model_builder` from `src/kompend/agents/base/spec.py`, `src/kompend/agents/base/agent.py` (`model_builder` class var and `__init_subclass__` copy), `src/kompend/agents/decision.py` (5 `AgentSpec`s), `src/kompend/agents/traversal.py`, `src/kompend/agents/decision_probe.py`. All decision agents now build through `build_model` like every other agent.
  - `_resolve_compaction_judge` in `src/kompend/agents/base/context.py` switches from `build_decision_model` to `build_model`.
  - Until Phase 3 removes `KompendModel`, guard its application so `isinstance(delegate, DecisionModel)` skips `KompendModel` (and skips chat-only ceiling settings — delete ceiling settings now since native `AnthropicModel` handles `max_tokens`).
  - `KompendAgentBase` `model_settings` on `DecisionModel`: avoid setting chat-only options that `DecisionModel` warns about (`cache` only when `model.profile.get('supports_cache')`).
- Embeddings (`src/kompend/rag/vector_store.py`, `src/kompend/rag/embedding_pydantic.py`): delete `_KNOWN_EMBEDDING_PROVIDERS` and `to_pydantic_ai_embedding_string` whitelist; pass `provider:model` to `pydantic_ai.embeddings.infer_embedding_model(..., provider_factory=...)` using the same provider factory so custom `[providers.<name>]` endpoints and `voyageai`/`google`/`sentence-transformers` work uniformly. Keep `OllamaMediaEmbedder` multimodal wrapper. Update `diagnostics/models.py` `ping_embed_model` import of `to_pydantic_ai_embedding_string`.
- `kompend.toml.example`: sync provider/model comments and keys with `ProviderEndpoint` / `ProviderModelConfig` / `DEFAULTS` (`tests` assert sync).
- Tests: rewrite `tests/unit/test_llm_models.py` (keep tests asserting native model classes, `base_url`, protocol mapping, env-ref resolution, unknown provider errors, multi-endpoint per-model config; delete tests of `models.dev` catalogue URL building and SDK-default decision logic), delete `tests/unit/test_llm_catalog.py`, add tests for Google via `[providers.google]` and `google:` prefix, `opencode-go` single-block multi-endpoint config producing `OpenAIChatModel` / `AnthropicModel` / `SystemOneModel`, and decision agents resolving via `build_model`.
- Gate: T0/T1 pytest (`test_llm_models`, `test_config*`, `test_decision_agent`, `test_embedding*`, `test_vector_store*` etc.), `mise run typecheck`, `mise run lint`, `uv run python scripts/checks/all.py` (or `--fast` during iteration).

### Phase 2 — Context window and capabilities from native `model.profile` / `model.context_window`

Files:

- `src/kompend/llm/context_window.py` (363 -> ~80 lines):
  - Keep `ContextWindow` dataclass (`max_input`, `max_output`, `content_window_tokens`, `answer_reserve`, `input_budget`) and `answer_reserve_tokens` for `request_budget.py` — these feed kompend's request-splitting planner (never-crop rule).
  - Delete `ContextSource` discovery chain and its HTTP probes (`discover_context_window`'s Ollama/`/models` calls, `llmdb` lookup, `_profile_context_window`, `context_window_cap`, build-time `LLMConfigurationError` served-window comparison moved to doctor as a diagnostic). Removing `source: ContextSource` avoids `_CACHE_ENUMS` churn (`check_enum_cache.py`); if kept, update `_CACHE_ENUMS`.
  - New `context_window_for(model: Model, llm_cfg: LLMConfig, explicit: int | None = None) -> ContextWindow`:
    `raw = explicit or model.context_window or llm_cfg.fallback_max_input`; apply `llm_cfg.context_window` cap if set; keep `content_window_tokens` and `answer_reserve` as today. `max_output` planning uses `llm_cfg.fallback_max_output` (never sent on wire unless native provider defaults do so).
  - Update `src/kompend/llm/__init__.py` lazy exports accordingly.
- Update consumers of `discover_context_window` / `resolve_model_limits` (found earlier: `agents/base/agent.py`, `agents/base/context.py`, `agents/base/models.py`, `cli/cmds/knowledge/query.py`, `cli/workflow/post_compile.py`, `compilation/flows/references.py`, `compilation/source_search.py`, `compilation/two_phase/compiler.py`, `compilation/wicer.py`, `core/pipeline/stages/factory.py`, `diagnostics/models.py`, `diagnostics/runner.py`, `preprocessing/splitting/_judge.py`): compute `ContextWindow` from the **built model instance** (`model.context_window` via `context_window_for(model, llm_cfg)`) once per pipeline/agent instead of re-discovering from a string per call. Update stale docstrings/comments claiming "kompend sends no max_tokens anywhere" (native `AnthropicModel` does send its profile default).
- Delete `src/kompend/llm/reasoning.py` (239): `compile.llm.reasoning_effort` maps to native `thinking` (`ModelSettings['thinking']`): `none` -> `False`, `default`/`None` -> omitted, `low`/`medium`/`high`/`max` -> passed as-is. Pass into `Agent(model_settings=...)` (merged natively via `merge_model_settings`). Remove `_REASONING_REPORTED` / `detect_backend` / `wire_for` / `render_wire` from `agents/base/models.py` and `KompendModel`. Keep `explicit_reasoning_effort` only as a 4-line mapping to `ModelSettings` `openai_reasoning_effort`/`thinking` if retained.
- `src/kompend/diagnostics/models.py` & `capabilities.py`: use built model's `model.context_window` / `model.profile` for offline profile checks; keep live `probe_native_structured_output` / `probe_prompted_structured_output` / `probe_compact_format` probes (they test live endpoint behavior beyond profile claims). Replace `provider_api_type` / `check_output_ceiling` with `isinstance(model, AnthropicModel)` check or report native `profile.get('anthropic_max_output_tokens')` without custom ceiling computation. Update `tests/unit/test_llm_context_window.py` (420 -> ~100 lines) and `test_reasoning.py` (143 -> delete or fold ~20 lines into model-settings tests), `test_doctor_decision.py`, `test_cli_doctor_status.py`.
- Gate: T0/T1 + targeted `test_request_budget`, `test_input_fit_gate`, `test_context_*`, `mise run typecheck`, `mise run lint`, enforcement `all.py`.

### Phase 3 — Delete `KompendModel`, plugin registry, breaker, dead HTTP transport; native retry/fallback

Files:

- `src/kompend/agents/kompend_model.py` (350) -> **delete**.
  Create `src/kompend/agents/base/model_hooks.py` (~140 lines): an `AbstractCapability` implementing hooks for:
  - usage recording into `UsageTracker` (`ModelResponse.usage` token counts; wall-clock `monotonic()` timing; thread-safe `UsageTracker` unchanged);
  - optional `KOMP_DEBUG_LLM_DIR` JSON dump (reuse slimmed `debug.py` helper);
  - structured repair (`SurrogateScrubber` + `ToolCallRepair` logic from `postprocess.py`) on the response the graph validates — consolidate with existing `make_response_repair_hook` so stream and non-stream repair live in one place (check `request_parameters.output_mode` / `DecisionModel` to never rewrite decision responses);
  - blank structured-output guard (`EmptyAnswerError` after 1 resample) **only** when request is non-text output mode, model is not a `DecisionModel`, and response has no `ToolCallPart`/non-blank `TextPart`.
  - Because it is a capability rather than a `Model` subclass, it wraps `DecisionModel`, `AnthropicModel`, `GoogleModel`, `OpenAIChatModel`, and `ModelFallback` uniformly with zero special `model_builder` plumbing.
- `src/kompend/llm/postprocess.py` (479 -> ~120 lines):
  - Delete the global string-keyed `_registry` plugin dict, `register_postprocessor` decorator, `pipeline_from_registry`, `list_registered_processors`, `get_registered_processor`, `ResponsePipeline` wrapper classes, `ResponsePostprocessor` runtime Protocol, `DebugSaver`/`UsageRecorder` plugin classes.
  - Keep pure functions `scrub_surrogates(text)` and `repair_tool_args(response, schema_resolver)` (using existing `kompend.llm.format.salvage_json` / `json_repair`). Grep and update all imports of removed names in `src` and `tests` before deleting them.
- `src/kompend/llm/debug.py` (199 -> ~60 lines): keep `save_debug_prompt` + serialization helper used by the capability hook (grep external imports first, e.g. `messages_to_debug_dicts` callers).
- Delete `src/kompend/llm/breaker.py` (184) and `tests/unit/test_breaker.py` (286):
  - Replace with native `ModelFallback(*fallback_models, fallback_on=(ModelRateLimitError, ModelQuotaExceededError, ModelUnavailableError, ModelServerError, ModelOverloadedError), sticky=True)` capability (per-agent/per-run instance so sticky state resets each run and never leaks across compiles) — covers quota-dead primary failover and keeps sticky until run end.
  - Transient retries: `RetryOnModelErrors(max_attempts=1 + llm.transient_retries, initial_delay=..., max_delay=..., retry_on=TRANSIENT_MODEL_ERRORS)` capability on chat agent requests where suitable, while keeping `src/kompend/agents/base/retries.py` (`invoke_agent`) for kompend's throughput-deadline (`request_ceiling_s` budget math) and unit-level error mapping — simplify `invoke_agent` by removing `breaker_for_tracker` and using native errors.
- Delete `src/kompend/llm/http_client.py` (156) and `tests/unit/test_http_client.py` (202) (already unused in `src`). If SDK-level transport retries are desired, set `ModelSettings(max_retries=...)` deliberately without double-retry multiplication against `RetryOnModelErrors` and `request_ceiling_s`.
- Consolidate `src/kompend/llm/overflow.py` (96) and `src/kompend/llm/errors.py` (151) into one `src/kompend/llm/errors.py` (~85 lines):
  - `is_transient_error(exc)`: `isinstance` against `pydantic_ai.capabilities.TRANSIENT_MODEL_ERRORS` (+ `ModelOverloadedError`, `ModelTimeoutError`, `TimeoutError`) walking `__cause__`/`__context__` for wrapped pipeline errors. No `httpx`/`httpx2` status-code set walks (pydantic-ai 2.83 maps `httpx2.TransportError` into `ModelConnectionError`/`ModelTimeoutError`).
  - `is_quota_refusal(exc)`: `isinstance` on `ModelQuotaExceededError` walking cause chain (pydantic-ai maps 429 quota bodies into this class).
  - `is_context_overflow(exc)`: `isinstance(exc, ModelContextWindowExceededError)` **plus** the verified llama.cpp fallback (`ModelRequestRejectedError`/`ModelHTTPError` containing `"exceeds the available context size"` or `"fills the context"`). Keep `stated_context_size` (~15-line regex) for stage window learning.
  - Delete `overflow.py` and update imports (`agents/base/retries.py`, `failure.py`, `agents/base/input_fit.py` etc.). Update `test_llm_overflow.py` (163 -> ~60 lines) to test native categories and the llama.cpp fallback.
- `src/kompend/agents/base/models.py` (231 -> ~70 lines):
  - `build_top_level_model` builds native `Model` via `build_model` (with `ConcurrencyLimitedModel` if `max_connections` set); `ModelFallback` capability attached in `_build_agent` handles fallback natively.
  - Delete `ceiling_model_settings`, `output_ceiling`, `estimate_prompt_tokens` (only used for ceiling — verify via grep before deleting; `request_text_chars` keep only if referenced elsewhere), `model_max_output`, `requires_output_ceiling` handling in `agent.py`.
  - Keep one repair hook (merged into `model_hooks.py`).
- `src/kompend/agents/base/agent.py`: remove `_output_ceiling` / `_estimate_prompt_tokens` / `_model_max_output` methods, `KompendModel` import and wrapping, `model_builder` class var, breaker hooks. Pass the native `Model` instance to pydantic `Agent(model, ...)` once per agent, plus the model-hooks capability and `ModelFallback` (when `fallback_models` non-empty) in `capabilities=[...]`. Verify `ReportContextUsage` (`ContextUsageMeasuredEvent`) still fires and updates `UsageTracker` via `on_usage_update`.
- `src/kompend/llm/__init__.py`: update `lazy_loader` `submod_attrs` to match surviving symbols only.
- `src/kompend/acp/endpoint_model.py`: replace `build_endpoint_model` hand-rolled `OpenAIChatModel`/`AnthropicModel` construction with `providers.py` factory + `infer_model` (ACP wire `LlmApiType` in `provider_store.py` stays — it's ACP JSON-RPC schema).
- Gate: T0/T1 pytest for agent base, model hooks, failure mapping, postprocess, ACP, and doctor suites, `mise run typecheck`, `mise run lint`, `all.py` enforcement gates.

### Phase 4 — Doctor decision checks, docs/DOX, skill docs

Files:

- `src/kompend/diagnostics/decision.py`:
  - `_shipped_limits`: when configured decision model builds a `DecisionModel`, read its `max_choice_options`, `max_score_levels`, `requires_instructions`, `max_questions` (or profile `decision_*` keys); when it's a chat/structured model, validate `model.profile` structured-output support (`supports_tools` / `supports_json_schema_output`) and skip SystemOne-only caps with a clear message.
  - `check_decision_connectivity` + `src/kompend/agents/decision_probe.py`: `DecisionProbeAgent` now uses normal `build_model`; report actual class/protocol (`via SystemOne` only when `isinstance(model, SystemOneModel)`, else `via Anthropic` / `via OpenAI` / `via Google`) instead of hardcoded SystemOne string.
  - Update `src/kompend/diagnostics/AGENTS.md` and `src/kompend/agents/AGENTS.md` rows that describe SystemOne-only decision probes and `DecisionProbeDeps`.
- DOX updates (mandatory per root `AGENTS.md` closeout):
  - `src/kompend/llm/AGENTS.md`: rewrite the "Model construction" section (currently claims catalogue-first order, contradicting `models.py`, and lists `claudinio`/`opencode-go` catalogue examples that no longer exist). Document: single `build_model`, native `infer_model` + native `Provider` classes, `OpenAICompatibleProvider` for custom OpenAI-compatible endpoints, `api_type` prefixes including `google`/`system-one`, per-model endpoint overrides, `model.context_window`/`profile` + `genai-prices` (no `llmdb` / no `models.dev` cache), `ModelSettings.thinking` for reasoning, `Capabilities`/`Hooks` instead of `KompendModel`, native error categories (`RetryOnModelErrors`/`ModelFallback` + llama.cpp overflow fallback). Keep size budget enforced by `check_dox.py`.
  - `src/kompend/core/config/AGENTS.md`: provider block fields and per-model overrides contract.
  - `src/kompend/agents/AGENTS.md`: remove `model_builder` / SystemOne-only `model_builder` hook references.
  - `docs/guides/configuration.md` and any `docs/` pages mentioning stale identifiers (`rg -n 'api_type|models.dev|model-catalogue|output-ceiling|build_decision_model|claudinio|KompendModel|kompend.llm.reasoning|http_client|breaker' README.md docs skills src tests scripts`). Remove references to deleted modules/config keys; document native `provider:model` strings and legacy `provider/model` normalization, Google configuration via `[providers.google]` and `google:`, and `decision.model` accepting any decision or structured-output model.
  - `skills/kompend/SKILL.md` (explicit `.agents/CHECKS.md` requirement after config key changes).
  - `tests/AGENTS.md` if it names deleted test conventions.

### Phase 5 — Verification and cleanup

Run in order:

1. `mise run format` and `mise run format-md`.
2. `mise run typecheck` (`ty check src/ tests/ scripts/`) — must pass with zero diagnostics; fix all lint findings from `mise run lint`.
3. `uv run python scripts/checks/all.py` (enforcement gates; `--fast` flag only if supported — check `scripts/checks/all.py --help` first). Pay attention to:
   - `check_dox.py` (AGENTS.md budgets)
   - `check_enum_cache.py` (`_CACHE_ENUMS` when `ContextWindow`/`StrEnum` cached)
   - `check_antipatterns.py` (no module-level mutable singletons, no `TYPE_CHECKING` blocks, no bare enum strings, no magic crop literals)
   - `check_config_literals.py` and `DEFAULTS` <-> `kompend.toml.example` sync tests
   - `analyze_codebase.py` (>350 lines/file report — touched modules must shrink, not grow)
4. Tiered pytest per `.agents/CHECKS.md` and `tests/AGENTS.md`:
   - T0/T1 during each phase (`KOMP_LLM_TRANSIENT_BACKOFF=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest <files> -q --no-header -p pytest_asyncio.plugin -p pytest_timeout`).
   - T2 once before finishing: `KOMP_LLM_TRANSIENT_BACKOFF=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest tests/unit -q --no-header --tb=short -p pytest_asyncio.plugin -p pytest_timeout`.
   - `uv run pytest tests/smoke` — CLI smoke spawns the real CLI (its documented suite includes an empty-vault offline compile; ask user before running it given the standing no-unapproved-compile rule).
5. `uv run mkdocs build --strict` after doc edits.
6. `git diff --check` and `git status --short` clean of stray files (leave existing ignored artifacts such as `demo-wiki-local` untouched unless user asks).
7. Do **not** run `scripts/build/build-wiki.ps1` or any LLM compile without explicit user approval. Do **not** commit or push unless asked.

## 7. Expected code reduction (conservative, from measured current line counts)

### Production files (model/provider refactor only)

| Module / file | Current lines | Action | Target lines | Net change |
|---|---:|---|---:|---:|
| `src/kompend/llm/models.py` | 659 | slim to native builder + legacy normalizer | ~120 | -539 |
| `src/kompend/llm/catalog.py` | 231 | delete (plus `llmdb` dependency) | 0 | -231 |
| `src/kompend/llm/context_window.py` | 363 | slim to `model.context_window` reader + reserve math | ~80 | -283 |
| `src/kompend/llm/reasoning.py` | 239 | delete (native `thinking` `ModelSettings`) | 0 | -239 |
| `src/kompend/llm/user_providers.py` | 175 | delete; replaced by `providers.py` | 0 (+90 new) | -85 |
| `src/kompend/llm/breaker.py` | 184 | delete (`ModelFallback`/`RetryOnModelErrors`) | 0 | -184 |
| `src/kompend/llm/http_client.py` | 156 | delete (dead code) | 0 | -156 |
| `src/kompend/llm/overflow.py` | 96 | fold 2 llama.cpp phrases into `errors.py` | 0 | -96 |
| `src/kompend/llm/errors.py` | 151 | classify native `ModelAPIError` subclasses | ~85 | -66 |
| `src/kompend/llm/model_id.py` | 43 | fold into `models.py` normalizer | 0 | -43 |
| `src/kompend/llm/postprocess.py` | 479 | keep pure repair functions; drop registry | ~120 | -359 |
| `src/kompend/llm/debug.py` | 199 | slim dump helper for hook | ~60 | -139 |
| `src/kompend/llm/__init__.py` | 52 | prune `lazy_loader` map | ~40 | -12 |
| `src/kompend/agents/kompend_model.py` | 350 | delete; replace with capability hook | 0 (+140 new) | -210 |
| `src/kompend/agents/base/models.py` | 231 | slim `build_top_level_model` + repair | ~70 | -161 |
| `src/kompend/agents/base/agent.py`, `spec.py`, `context.py`, `base/retries.py` | — | remove `model_builder`, ceiling props, breaker hooks | — | ~-250 |
| `decision.py`, `traversal.py`, `decision_probe.py` `model_builder` specs | — | remove per-spec builders | — | ~-40 |
| `diagnostics/` (`models.py`, `providers.py`, `decision.py`, `runner.py`) | — | drop catalogue/ceiling/SystemOne-only glue | — | ~-150 |
| `acp/endpoint_model.py`, `rag/vector_store.py`, `rag/embedding_pydantic.py` | — | share native provider/model factories | — | ~-110 |
| **Total model/provider refactor net** | | | | **~-3,360 lines** |

Separate Phase 0 cleanup (`src/kompend/agents/context_manager.py` moving from 1886 lines of private-method subclassing to ~600 lines of harness 0.83 composition): **additional ~-1,250 lines**, not counted in the model/provider subtotal above.

### Unit tests (deleting tests of reimplemented pydantic-ai internals)

- Deleted outright: `test_http_client.py` (202), `test_breaker.py` (286), `test_llm_catalog.py` (143), `test_decision_base_url.py` (21) = **-652 lines**.
- Shrunk: `test_llm_models.py` (690 -> ~200), `test_llm_context_window.py` (420 -> ~100), `test_kompend_model.py` (398 -> ~140), `test_model_id.py` (178 -> ~25), `test_reasoning.py` (143 -> ~20 or folded), `test_llm_overflow.py` (163 -> ~60), `test_postprocess.py` (104 -> ~60) = **~-1,700 lines net** (including new tests for config->native-class mapping, multi-endpoint config, and error categories).
- Combined expected reduction: **~3,300–3,500 net production lines** for the model/provider refactor (~4,600–4,800 including Phase 0 compaction cleanup), plus **~2,000+ test lines** removed.

## 8. Risks and mitigations (each grounded in verification above)

1. **Native `Model.context_window` is `None` on unlisted custom models** (verified with `hy4-flash` on `OpenAICompatibleProvider` without profile override).
   -> Always pass configured `context_window` into `profile={'context_window': N}` (on `OpenAICompatibleProvider` or `Model(profile=...)`) and keep `fallback_max_input` fallback in `context_window_for`.
2. **Passing `profile`/`settings` per model**: `infer_model` has no `profile=` parameter and `dataclasses.replace` fails on `Model` (private `_model_name` init field — verified).
   -> Pass `profile` to `OpenAICompatibleProvider(profile=...)` for OpenAI-compatible endpoints, and instantiate the known model class (`OpenAIChatModel`, `OpenAIResponsesModel`, `AnthropicModel`, `GoogleModel`, `SystemOneModel`, `TypeSafeModel`) with `provider=`, `profile=`, `settings=` in the small custom-endpoint builder. Native built-in providers go through `infer_model` untouched.
3. **Pydantic-ai `ModelContextWindowExceededError` misses llama.cpp phrasing** (verified live: llama.cpp messages classified `ModelRequestRejectedError`).
   -> Keep 2-phrase fallback in `is_context_overflow`.
4. **`DecisionModel` handling in `KompendAgentBase`**:
   - Never wrap `DecisionModel` in a bare `Model` subclass that drops `prepare_request` (root cause of the old split). With `Capabilities`/`Hooks` this cannot happen.
   - `model_settings` on `DecisionModel`: avoid `cache` when `profile.get('supports_cache')` is falsy, avoid `max_tokens` (`AnthropicModel` native handles it; never compute our own ceiling). Assert in unit tests with `FunctionModel`/mocked `DecisionModel` that `prepare_request` sees native parameters.
   - `ModelFallback(sticky=True)` state scope must be per agent/run instance (never module-global) so stickiness resets for a fresh compile run. If `ModelFallback`'s `context_window` reporting differs from `FallbackModel`'s min-window contract, pass the explicit min-window `ContextWindow` to `RequestBudget` — kompend's budget planner already tracks windows per stage.
5. **Ollama `num_ctx` and vision**: removing synchronous `ollama.show()` probes from `build_model` could regress local Ollama context sizing if `num_ctx` is never sent (Ollama defaults to its server `num_ctx`, e.g. 4096).
   -> Resolve Ollama `num_ctx` once at pipeline/agent construction (or from configured `context_window`) and pass `extra_body={'options': {'num_ctx': ctx}}` on the `OllamaModel(settings=...)`; cache `ollama.show()` lookups (`@functools.cache` on frozen input, per `CHECKS.md` cache rules) so repeated agents share one probe. For local Ollama vision models outside pydantic-ai's family profiles, allow `profile = {'supports_image_input': true}` in `models."..."` or cached `ollama.show()` capability lookup in `resolve_vlm_model` (never per request).
6. **`agent-client-protocol` 1.2.0rc1 is a prerelease** and `fastmcp-slim` moved 4.2.7 -> 4.2.5.
   -> Phase 0 runs ACP and MCP unit test files explicitly and checks `pydantic_ai_harness.experimental.acp` behavior at runtime (`ProviderInfo.provider_id`, `providers/set` schemas). Switch `agent-client-protocol` constraint to stable `>=1.2.0,<1.3` as soon as a stable release is available.
7. **CLI startup import cost** (smoke tier measures CLI spawn cost):
   -> Import `infer_model`, `parse_model_id` and provider classes from `pydantic_ai` at module level per `CHECKS.md` (no `import_module` string probing needed in `providers.py` — pydantic-ai's provider modules import vendor SDKs lazily inside `try: ... except ImportError` blocks; `OpenAICompatibleProvider` uses `openai` SDK which `pydantic-ai-slim[openai]` already installs). Keep `kompend.llm` `lazy_loader` so `import kompend.llm` stays light; run `tests/smoke` (with user OK) to confirm startup floor unchanged.
8. **No silent fallback / never crop** (root `AGENTS.md`):
   -> Keep `RequestFitGuard` (`src/kompend/agents/base/input_fit.py`), request-budget splitting, and `content_window_tokens` (kompend's never-crop guarantees — pydantic-ai does not split oversized source payloads). Change only where their window number comes from (`model.context_window` instead of the custom 6-tier probe chain).
