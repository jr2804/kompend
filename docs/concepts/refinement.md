---
---

# Targeted Refinement

Targeted refinement is kompend's self-correcting follow-up to compilation: it
probes, evaluates, diagnoses and regenerates **only the pages you select**,
and keeps the result only when it measurably improves the wiki. It is the
supported successor of the whole-corpus WiCER loop.

## Why targeted

The whole-corpus loop recompiled everything after every diagnosis round: the
pin set is part of the generation unit scope, so new pins change the
generation conversation id and invalidate every finished transcript. A
compile that already took hours paid for a second full compile per
refinement round. Targeted refinement never recompiles the corpus — the
baseline wiki is loaded from the compiled snapshot, and only the units that
produce the selected targets run again.

## The targeted loop

```bash
kompend refine --page "Audio Quality" --concept "Loudness Range" --source 3gpp-ts-26251
```

1. **Baseline** — the compiled wiki is loaded from the vault snapshot
   (`kompend compile` must have run before).
2. **Scope** — the selectors match pages (node id or title), concepts (by
   normalized name) and sources (by stem). Every matched page contributes its
   concept key to the regeneration set; the sources behind them supply the
   probe material.
3. **Probes** — probe Q&A pairs are generated from the targets' source text
   only, and cached under the shared `probe` layer, so the same batch is
   never paid for twice.
4. **Evaluate** — the judge scores the baseline's scoped pages against the
   probes (cached under `wicer-eval`). A probe that no judge call covered is
   unevaluated, never wrong.
5. **Diagnose** — the failures are diagnosed into critical facts: specific
   claims the refined pages must carry. Generic pinning ("include more
   detail") scores poorly; targeted facts score well.
6. **Regenerate** — only the affected units run, through the two-phase
   generation flow with a narrowed extraction set and the diagnosed facts
   pinned to that call alone. Units outside the scope keep their baseline
   pages, transcripts and cache hits — they are not in the call at all.
7. **Merge** — candidate pages replace the baseline pages they belong to
   (matched by node id or concept key); the replaced page keeps its id,
   hierarchy fields and inbound edges, so the wiki graph stays intact.
8. **Gate** — baseline and candidate are judged on the same fixed, cached
   probe set, and the candidate replaces the baseline only on strict
   improvement (below).

An accepted candidate seeds the next round when
`compile.budget.refine_max_iterations` allows more; the default of `1` keeps
a refinement a single gated candidate. `compile.budget.refine_max_seconds`
(default `1800`, `0` unbounded) caps the refinement clock — baseline loading
and the parse/chunk/resolve caches are not charged to it.

## The improvement gate

Both wikis are scored on the same probe set by the same judge. The metrics:

| Metric | Direction |
|--------|-----------|
| Probes passed | more is better |
| Catastrophic failures (judge score 1/5) | fewer is better |
| Mean score | higher is better |
| Citation coverage (scoped pages carrying a `[source:range]` citation) | higher is better |

- **Strict improvement** — no metric regressed and at least one improved →
  the candidate is accepted.
- **Regression** — the primary metric (probes passed) dropped, or a safety
  metric regressed without a gain → the candidate is discarded and the loop
  stops.
- **Equal** — the candidate is discarded and the loop stops.
- **Mixed** — some metrics up, some down → the decision model adjudicates
  when one is configured (`[decision]`); its verdict and the metrics are
  recorded. Without a decision model the candidate is discarded (fail
  closed).

The verdict, the metrics of both wikis, the adjudication state and the stop
reason are recorded in the wiki metadata (`refine_*` keys) and printed by
the command (`--json` for machine readability).

## Unaffected work stays intact

Refinement regenerates through the two-phase compiler with the narrowed
extraction set: the generation deps carry the pin set the affected units
actually ran with, so their transcripts persist under the refinement's own
conversation, and a crash resumes just those units. Everything else — the
baseline pages, their transcripts, the extraction cache — is untouched.

## Experimental whole-corpus mode

The original WiCER loop (compile-evaluate-refine over the whole corpus, after
[arXiv:2605.07068v1](https://arxiv.org/pdf/2605.07068v1)) remains available
as an explicit, benchmark-only experiment:

```toml
[compile]
compiler = "wicer"
experimental_wicer_whole_corpus = true
```

`compiler = "wicer"` alone is refused — the factory raises and names
`kompend refine` — because a new pin set changes the generation conversation
id and invalidates every finished transcript. The mode's budget keys
(`compile.budget.wicer_max_iterations`, `wicer_max_seconds`) and its probe /
judge agents are unchanged; targeted refinement reuses the same probe,
evaluate and diagnose steps (and their cache layers) on the selected scope.

## Implementation

| Component | File | Purpose |
|-----------|------|---------|
| `TargetedRefiner` | `compilation/refinement.py` | Scope, loop, merge, gate, metadata |
| `WiCERCompiler` steps | `compilation/wicer.py` | Probe generation, evaluation, diagnosis (shared cache layers) |
| `WicerProbeAgent` / `WicerEvaluateAgent` / `WicerDiagnoseAgent` | `agents/wicer.py` | The three loop agents |
| `RefinementGateAgent` | `agents/decision.py` | Decision-model adjudication of the mixed band |
| `kompend refine` | `cli/cmds/pipeline/refine.py` | Target selection, baseline load, persistence, verdict output |
