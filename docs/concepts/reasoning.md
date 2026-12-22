# Reasoning levels

`compile.llm.reasoning_effort` is one of `none`, `low`, `medium`, `high`,
`max`, or `default` (unset). Kompend maps it onto pydantic-ai's native
`thinking` model setting: `none` becomes `False`, `default`/unset omits the
setting so the provider default applies, and the other levels pass through
as named thinking levels. Pydantic-ai then renders each level onto the
serving backend (OpenAI reasoning effort, Anthropic thinking, Google
thinking config, Ollama family profiles, ...) and degrades levels the
model profile cannot express.

Historic spellings still parse (`off` -> `none`, `minimal` -> `low`,
`xhigh`/`ultra` -> `max`).

## Per-model override

A server that needs a raw value the generic levels cannot express can name
it verbatim:

```toml
[providers.my-server.models."my-model"]
explicit_reasoning_effort = "medium"
```

The value is forwarded to the model's native reasoning field
(`openai_reasoning_effort` for OpenAI-compatible endpoints, `thinking`
elsewhere); `none`/`off` disables thinking. It is an adapter for an
unusual vocabulary, not a model catalogue.
