# Model Selection

Which local model should compile your wiki? This guide covers the hardware
floor, the models that fit it, the quantization choices that matter, and a
short protocol for deciding with measurements instead of leaderboards.

!!! warning "The data on this page ages in months"
    Collected **2026-12-14**. Local-model generations arrive every few
    months, and a table like this one is stale as soon as the next family
    ships. Every number names its source; vendor figures are vendor figures,
    and third-party measurements are that site's hardware, not yours.
    Re-check before buying hardware — [Re-checking this page](#re-checking-this-page)
    lists what to look at.

## The baseline: 8 GB of VRAM

kompend would rather run on less, and a 4–6 GB card can drive extraction or
lint. But **8 GB (about 7 GB usable) is the practical floor for a compile
model**, because the model must hold its weights *and* the KV cache for a
32–64 K-token request at the same time. Below 8 GB only 1–2 B models fit, and
those cannot hold the page-writing contract (see
[Not suitable](#not-suitable)). A used RTX 3060/4060 or an 8 GB laptop GPU is
therefore the minimum we would call usable, not a compromise we recommend.

Two consequences of that math:

- **Context costs memory like weights do.** At 8 GB you get a 9 B model at
  32 K with f16 KV, 64 K with `q8_0`, or 128 K with `q4_0` — the KV cache type
  is a first-class choice, not an afterthought.
- **Total size beats active size for mixtures of experts.** An MoE reads only
  its active experts per token, but every expert must remain *addressable*, so
  a 30 B-A3B needs 18–22 GB of combined VRAM and RAM. Offload works; it is
  slower and needs RAM.

## What kompend needs from a model

The compile model is not a chatbot. In one session it must:

- call five tools correctly (`read_segment`, `fetch_concepts`,
  `search_sources`, `read_source_window`, `list_known_titles`);
- emit **one JSON object with 1–12 pages of 3–10 KB of cited prose each**
  (`GenerationOutput`), inside a 32–64 K-token request;
- keep thinking off or low, because reasoning and the answer share the output
  budget, and an empty final answer is a failed unit;
- survive quantization-induced JSON damage — the failure mode that matters
  most here.

Public tool-calling benchmarks measure the first point, not the second. That is
why [the evaluation protocol](#quick-evaluation-protocol) ends with kompend's
own harness.

## Fit arithmetic

Weights ≈ parameters × bits per weight ÷ 8, plus the KV cache. At 8 GB
(≈7 GB usable) the measured full-fit set looks like this:

| Model | Quant | Weights | Context at 8 GB (f16 / q8 KV) |
|---|---|---|---|
| Qwen3.5 9B | Q4_K_M | 5.7–6.3 GB | 32 K / 64 K |
| Gemma 4 E4B | Q5_K_M | 5.5–5.8 GB | 64 K / 128 K |
| Qwen3.5 4B | Q8_0 | 4.5–5.1 GB | 64 K / 128 K |
| Gemma 4 E2B | Q5_K_M | ~4 GB | 64 K / 128 K |
| Nemotron 3 Nano 4B | Q8_0 | 4.2–4.6 GB | 128 K / 256 K |
| LFM3 1.7B | Q8_0 | 1.9–2.1 GB | 256 K |

Source: [Local LLM Advisor's 8 GB table](https://localllmadvisor.com/vram/8gb.html)
(2026-12), measured on an RTX 4060 where available and scaled otherwise.

## Models that fit fully and are worth testing

| Model | Shape | Quant / size | Evidence | Why it fits kompend |
|---|---|---|---|---|
| **Qwen3.5-9B** | dense 9 B, hybrid Gated DeltaNet + attention, 262 K context, Apache-2.0 | Q4_K_M, 6.3 GB | BFCL-V4 **66.1**, τ²-bench **79.1**, IFEval 91.5 ([card](https://huggingface.co/Qwen/Qwen3.5-9B)) | Best measured agentic numbers that still fit; the natural 8 GB successor to a 30 B-A3B |
| **Gemma 4 E4B** | 4.5 B effective / 8 B with embeddings, 128 K, Gemma licence | Q5_K_M, 5.8 GB | τ² Retail **57.5 %**; E2B only 29.4 % ([card](https://gemma.ai/models/gemma-4/model-card/)) | Strongest sub-6 GB agentic result; take E4B, not E2B |
| **LFM2.5-8B-A1B** | **MoE 8.3 B total / 1.5 B active**, 128 K, hybrid conv + GQA | Q5_K_M, ~5.5 GB (est.) | BFCLv3 64.4, BFCLv4 48.5, τ² Telecom **88.1**, IFEval 91.8 ([card](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B)) | MoE speed and 128 K with full residency — the small-total/small-active case |
| **Spark-X2.6-4B** | dense 4 B, on-device-agent focus, three thinking levels, Apache-2.0 | Q6_K / Q8_0 | Vendor: best-in-class under 5 B, matches some 9 B ([card](https://huggingface.co/XHToken/Spark-X2.6-4B)) | Explicitly built for structured extraction on a short subagent budget; thinking can be **off** |
| **Nanbeige4.3-3B** | dense 3 B, Looped Transformer, **512 K context**, Apache-2.0 | Q6_K, 3.47 GB (QAT; Q4_K_M 2.60 GB) | Vendor: Toolathlon 64.8, Claw-Eval 72.0, SkillsBench 50.7, Terminal-Bench 2.1 68.6; no BFCL/τ² ([card](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)) | Agentic model distilled from its 33 B sibling, with a non-thinking mode; QAT quants mean Q4/Q6 are trained under quantized KV, not just compressed. Verify your runtime parses its XML tool template |
| **Dory1.0-4B** | 4 B looped (latent-recurrent) nGPT, SWA + full attention, **256 K**, English, OpenMDW-1.1 | Q5_K_M, 3.42 GB | τ³ Banking 11.6 / 12.9 / 14.7 at 1 / 2 / 4 loops; SWE-bench 50.3 / 59.5 / 61.8; IFBench 79 ([card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF)) | Elastic loops (1/2/4) trade compute for accuracy at fixed weights; last-loop KV keeps context memory flat; tool calls documented for llama.cpp (`--jinja`). Needs the Dory llama.cpp fork (PR #30306) until merged |
| **MiniCPM5-2B** | dense 2 B, 131 K, tool/agent training, Apache-2.0 | Q8_0, ~2.2 GB | Vendor: 2 B-class SOTA, beats several larger models in its own table ([card](https://huggingface.co/openbmb/MiniCPM5-2B)) | Cheapest credible option; good side-task or distillation base |
| **Qwen3.5-4B** | dense 4 B, same hybrid family | Q8_0, 5.1 GB | BFCL-V4 50.3, τ² 79.9 ([card](https://huggingface.co/Qwen/Qwen3.5-4B)) | Middle ground; clearly weaker than the 9 B at tool selection |
| **Nemotron 3 Nano 4B** | dense 4 B, NVIDIA agent focus | Q8_0, 4.6 GB | Few public tool numbers | One harness run, no more |

Tool-specialist options, if the job is dispatch rather than prose:
**ToolACE-2-Llama-3.1-8B** and **Functionary-small-v3.2** lead BFCL v3 at 8 B
in [EdgeVox's report](https://edgevox.nrl.ai/documentation/reports/slm-tool-calling-benchmark);
**xLAM-2** is strongest at every size but **CC-BY-NC-4.0**, so not for
commercial deployment. All of them are tuned for tool dispatch, not for
multi-page cited prose — treat them as extraction or side-task candidates.

## Mixtures of experts with offload

The rule: total experts must be addressable in VRAM + RAM; only the active
ones are read per token. On 8 GB VRAM the reported speeds are:

| Model | Total / active | Q4 size | Reported speed |
|---|---|---|---|
| gpt-oss-20B | 21 B / 3.6 B | 12.0 GB | 47 tok/s |
| MiniCPM5-15B-A2.5B | 15 B / 2.5 B | 9.6 GB | 80 tok/s |
| LFM2.5-24B-A2B | 24 B / 2 B | 14.9 GB | 55 tok/s |
| GLM-4.7-Flash | 31 B / ~3 B | 19.2 GB | 41 tok/s |
| Qwen3-30B-A3B | 30 B / 3 B | ~18 GB | 35–37 tok/s |
| Nemotron 3 Nano 30B-A3B | 31.6 B / 3 B | 24.8 GB | 25–28 tok/s |

Sources: [Local LLM Advisor](https://localllmadvisor.com/vram/8gb.html) and
[StrataLLM's MoE directory](https://stratallm.org/models/). Practical floor:
**8 GB VRAM + 32 GB RAM** for the 15–20 B class, 64 GB for 30 B+. These are
estimates; RAM bandwidth decides your real decode rate. This is the same
pattern as running a 30–35 B-A3B today, and it is a legitimate way to get
9–14 B-class quality on an 8 GB card — at the cost of RAM and latency.

## Loop transformers

Two 2026 families share one idea: reuse a block of layers instead of adding
parameters. The weights stay small and the compute per token grows with the
loop count — a different way to spend an 8 GB budget than a bigger quant.

**NVIDIA Dory1.0-4B** (Q5_K_M 3.42 GB, 256 K, English, OpenMDW-1.1) is the
practical one for this card: 1 loop for cheap work (extraction, lint,
classification), 2 as the documented default, 4 when a generation pass needs
the accuracy. *Last-loop* KV caching keeps the cache flat across loops;
per-loop caching grows it, so enable the former on 8 GB. Tool calling is
documented (llama.cpp `--jinja`, or vLLM's `qwen3_coder` parser), and the GGUF
is official. The caveat is runtime: llama.cpp support lives in PR #30306 at
the time of writing, so it is not an Ollama-mainline model — kompend can
point its OpenAI-compatible endpoint at that llama-server instead.

**SenseNova-Loop-9B** (Q4_K_M 5.4 GB, 512 K training context, Apache-2.0,
multimodal) turns 32 physical layers into 56 executions and reports agentic
scores near Qwen3.8-27B (NL2Repo 41.4 vs 44.6; AIDABench 65.3 vs 65.0). It is
not a first choice on 8 GB: the card puts 4-bit weights + 8-bit KV at 256 K
context at roughly 15 GiB, so this card can only run short contexts
(text-only, roughly 32–64 K with `q8_0` KV), and its GGUF requires the
`sensenova_loop` llama.cpp build (PR #32588), was quantized without an
importance matrix, and its long-context accuracy is untested. There is no
smaller Loop variant; the 8 B "MoT" models are a different architecture.

## Not suitable

- **Base checkpoints** (no instruction tuning, no tool template):
  `Qwen3.5-9B-Base`, `Spark-X2.6-4B-Base`, `LFM3-1.7B-Base`.
- **Embedding, rerank, OCR, vision and audio models**: Qwen3-Embedding,
  EmbeddingGemma, MiniCPM-OCR/V, LFM-VL/Omni/Audio, VoxCPM. kompend routes
  those jobs to dedicated stages; none can compile text.
- **Code-specialised models** (Qwen3-Coder-30B-A3B, coding-agent distills):
  narrow training, weak at definitions and cross-source synthesis — and 30 B
  needs offload anyway.
- **Reasoning-only distills** (DeepSeek-R1-Distill-Qwen-7B/32B): long
  chain-of-thought, tool calls wrapped in thinking; EdgeVox had to strip
  `thinking` blocks before tool extraction for this family.
- **Dense 24 B and larger on 8 GB**: 27–33 B at Q4 is 17–24 GB and runs at
  **3–5 tok/s** with partial offload — days for an 800-page corpus.
- **1 B and below as the compile model**: measured function-call rates are
  0.30 for Llama-3.2-1B versus 0.84 for Qwen3-1.7B (4-bit tool-call
  benchmark), and Qwen3.5-0.8B scores 9 on the Artificial Analysis
  intelligence index. They cannot hold the page contract.
- **A model with no working tool/reasoning parser in your runtime**: the
  family's wire format must be understood by llama.cpp/Ollama/vLLM, or the
  model narrates instead of calling.

## Quantization: Q5 is the agent-safe floor

The strongest evidence is a 19,200-case paired study of quantized tool use
([HF, 2026-10](https://huggingface.co/blog/pbhappliedsystems/q4-k-m-vs-q5-k-m-for-agents)):

- Mistral-Nemo at **Q4_K_M degraded 5 of 8 agent capabilities**, worst the
  structured-output-with-prose case (**−28 points**) and bare tool calls
  (**−21.5**).
- The same model at **Q5_K_M and Q8_0 changed nothing significant**; Q5 was
  8.73 GB against 7.48 GB at Q4 (from 24.5 GB F16).
- The cliff is between Q4 and Q5 — for that family.

Sensitivity is **model-dependent**: Qwen3-0.6B/1.7B barely move under
quantization, while Llama-3.2-1B degrades at every level down to Q8_0
([quant-call bench](https://github.com/Happynood/quant-toolcall-bench)).
Model family predicts sensitivity better than size does.

| Situation | Choice |
|---|---|
| Model fits at Q5_K_M/Q6_K | take it — no reason to drop to Q4 |
| 2–4 B model | Q8_0; it is small enough that quality is free |
| MoE with uneven layer sensitivity | Unsloth dynamic (`UD-Q4_K_XL`) rather than plain Q4_K_M |
| Q4_K_M is the only fit | acceptable **after** the harness passes, never by default |
| Long context | `q8_0` or `q4_0` KV cache; f16 KV is what usually blows the budget |
| Always | never Q2/Q3 for an agent |

Quantized lanes measured 1.7–2.7× faster than F16 on matched hardware; the
quality question is the one to settle first.

## The "1 B is enough" claim

A widely shared post credits Andrej Karpathy with saying a 1 B model beats
most current LLMs. The fact-check is worth knowing
([summary](https://www.skool.com/burstiness-and-perplexity/karpathys-1b-is-enough-quote-checked-and-the-8b-model-tested-on-my-mac-studio?p=e889694a)):
in No Priors Ep. 80 (Sept 2024) he argued models waste capacity remembering
things that do not matter and predicted "even a billion suffices" — a
**prediction about task-specific models**, not a benchmark result. The 90 %
figure and the "beats most current LLMs" wording are not in the clip.

The useful lesson for kompend is the principle: put capacity into the task.
That argues for fine-tuning a 1.7–2 B model on kompend's own transcripts
(they are persisted in `.kompend/steps.db`) rather than expecting an
off-the-shelf 1 B to compile a wiki. A task-tuned 2 B can plausibly beat a
9 B generalist *on extraction or page writing*, and it fits in 2–3 GB.

## Quick evaluation protocol

Public leaderboards measure tool *selection*; kompend's hard part is large
structured prose. Evaluate in three stages, in this order.

**Stage 0 — fit (minutes).** Weights + KV at the context you need, inside
7 GB. Confirm the runtime parses the model's tool template (`--jinja` in
llama.cpp; the matching vLLM parser).

**Stage 1 — agent gate (about 20 minutes).** Run a public tool-call harness
before kompend sees the model: `quant-toolcall-bench` (one command, BFCL v4
subset, reports schema validity, tool selection, argument correctness,
function-call rate) or the same authors' `quant_eval`. Require no significant
drop against the same model at Q5/Q8 and ≥90 % valid simple calls.

**Stage 2 — kompend micro-run (15–30 minutes).** Use the repository's own
harness on one document:

```powershell
uv run python tools/spike_granularity_batch/run_spike.py `
  --source D:/SVN/Projects/Tech/pyvas/wiki/sources/26254-j10.docx `
  --model <provider/model> --runs topic:12 --reasoning low
```

It reports pages per hour, requests per page, halvings, holes, concept count
and aspect coverage; the run log adds the kompend-specific failures
(`Converted TextPart to ToolCallPart` repairs, empty answers, output-limit
shrinks). Compare against the same document on your current model.

**Stage 3 — accept, then scale.** Accept only with zero `request_budget`
failures, zero halvings, every fetched concept paged, citations on every
page, repairs under ~5 % of requests, and throughput within about 2× of the
current model. Then run a full corpus.

## Re-checking this page

Data collected **2026-12-14** from:

- Model cards: [Gemma 4](https://gemma.ai/models/gemma-4/model-card/),
  [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B),
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B),
  [LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B),
  [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B),
  [Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B),
  [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B),
  [Dory1.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF),
  [SenseNova-Loop-9B](https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF),
  [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B),
  [gpt-oss-20B](https://huggingface.co/openai/gpt-oss-20b).
- Hardware: [Local LLM Advisor, 8 GB](https://localllmadvisor.com/vram/8gb.html),
  [StrataLLM MoE directory](https://stratallm.org/models/).
- Tool calling under quantization:
  [Q4_K_M vs Q5_K_M, 19,200 paired results](https://huggingface.co/blog/pbhappliedsystems/q4-k-m-vs-q5-k-m-for-agents),
  [quant-toolcall-bench](https://github.com/Happynood/quant-toolcall-bench),
  [EdgeVox SLM tool-calling report](https://edgevox.nrl.ai/documentation/reports/slm-tool-calling-benchmark).
- Intelligence comparison: [Artificial Analysis on Qwen3.5 small models](https://artificialanalysis.ai/articles/qwen3-5-small-models).

When re-checking, ask in this order: (1) did a new ≤10 B family ship with
tool-calling numbers? (2) does the 8 GB table still list it as a full fit at a
usable context? (3) does an independent quant study confirm Q5-level fidelity
for that family? Then run Stage 2 — the harness is the only measurement that
speaks for your corpus.

!!! note "No kompend measurement yet"
    This page ranks *candidates*. Apart from your own corpus baseline, none
    of these models has been measured through kompend's harness in this
    repository; the tables are vendor and third-party data, kept honest by
    the protocol above.
