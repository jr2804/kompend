# Reasoning levels

Kompend asks for a reasoning level with five backend-independent rungs, then
translates that rung into whatever the model's server actually understands.
The point is that `low` means "a little thinking" whether the backend speaks
`reasoning_effort`, an Anthropic thinking budget, or a chat-template switch.

## The five rungs

| Level | Rung | Meaning |
|-------|------|---------|
| `none` | 0 | Off. The gate every backend must be able to express. |
| `low` | 1 | A little thinking. |
| `medium` | 2 | The default working level. |
| `high` | 3 | Deliberate reasoning. |
| `max` | 4 | As much as the backend's strongest setting allows. |

`default` is the unset sentinel: nothing is injected and the provider's own
default applies. The historic spellings `off`, `minimal`, `xhigh` and `ultra`
still parse, folded onto `none`, `low` and `max`.

## What a rung becomes

Each backend declares the ordered *on* settings it can distinguish; the rung
is interpolated onto that list and never overshoots it. A model with fewer
levels therefore degrades downward — asking for `max` on a two-entry ladder
takes its strongest entry, never a fictional extra one.

| Backend | On ladder | Off |
|---------|-----------|-----|
| openai-chat / openai-responses | `low`, `medium`, `high`, `xhigh` | `reasoning_effort: "none"` + `chat_template_kwargs.enable_thinking = false` |
| anthropic | `low`, `medium`, `high`, `xhigh` | thinking disabled |
| ollama | `low`, `medium`, `high` | `think: false` |

Two details are deliberate:

- **`off` is a gate, not a rung.** A backend that cannot stop thinking cannot
  honour rung 0, so it has no business claiming the ladder at all.
- **The off switch bypasses the capability profile.** pydantic-ai drops the
  unified `thinking` setting when a model's profile says it does not support
  thinking — which is true for most locally served models. Kompend therefore
  also sends the native field directly, so "off" is actually off.

The level is also the cost knob for a *bounded* run: each rung carries a share
of the answer reserve (0, 1/8, 1/4, 1/2, 1) that a watchdog may spend on
thinking before it aborts the request. That is what keeps a one-level server
useful: the gate and the budget still give five distinct costs.

## Per-model override

A server that needs a value the ladder cannot produce can name it verbatim:

```toml
[providers.my-server.models."my-model"]
explicit_reasoning_effort = "medium"
```

The value wins over the generic rung for that model, is forwarded unchanged,
and still derives the on/off gate (`none`/`off` disables thinking). It is an
adapter for an unusual vocabulary, not a way to maintain a model catalogue.

Kompend logs the resolved setting once per model per run, so a compile log
states what it actually sent rather than what was configured.
