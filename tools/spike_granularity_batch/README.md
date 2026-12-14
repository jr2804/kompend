# Spike: extraction granularity x concepts per segment

One experiment, two questions:

| Bead | Question | Signal in `summary.md` |
|---|---|---|
| `knox-hi4m.2` | Does the topic shape work on a real document? | `with aspects` (share of fetched concepts carrying a non-empty `aspects` list), `concepts`, `pages` vs the aspect baseline |
| `knox-e4u7` | Should a unit own 6 or 12 concepts? | `pages/h`, `req/page`, `halvings`, `holes`, `units` at each batch size |

The knobs are orthogonal — `compile.llm.extraction_granularity` shapes what a
concept *is*, `compile.budget.concepts_per_segment` shapes how many a unit
carries — so a 2x2 on one document answers both without two campaigns.

## Running it

```powershell
uv run python tools/spike_granularity_batch/run_spike.py `
  --source D:/SVN/Projects/Tech/pyvas/wiki/sources/26254-j10.docx `
  --model rusting-strata/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
```

It runs the real CLI, four times, each in a fresh scratch vault under
`work/` with only that document copied in. Nothing in the repository or in
your vault is touched; each run's extraction cache and step transcripts are
its own, so runs cannot contaminate each other.

Defaults: `--runs aspect:12,aspect:6,topic:12,topic:6`,
`--reasoning low`, `--workdir tools/spike_granularity_batch/work`.

Expect roughly: extraction a couple of minutes per granularity (the batch-size
runs of the same granularity could reuse it, but isolation is worth more than
two minutes here), generation proportional to the page count.

## Reading the result

- **Page count is counted through the pipeline's own validator.** A
  `final_result` submission counts only when it validates as
  `GenerationOutput` — the same check `step_recovery.extract_final_output`
  applies — because a model that emits its call as prose gets its text
  reparsed into a dict whose keys are sentences (the first smoke run counted
  1045 "pages" that way). `extract_s` / `generate_s` come from the compile
  summary line, so the batch-size comparison can separate generation time from
  the extraction both runs of a granularity pay.
- **The concept pool decides the topic shape, not the aspect share.** The
  extractor fills `aspects` even at `aspect` granularity (measured on the
  smoke document: 86 % of concepts), so a high share proves nothing on its
  own. Read `concepts.json`: topic mode names the subject (`Spread
  Coherence`) with several aspects under it, aspect mode names each aspect
  (`Spread Coherence Coding`, `… Decoding`, `… Panning`) and the page count
  stays at the aspect baseline. `mean aspects per topic` > 1 is supporting
  evidence, not the verdict.
- **6 vs 12** is decided by `pages/h` and `req/page` at equal quality: the
  smaller batch wins only if it produces more pages per hour, with fewer
  halvings and holes, and the same pages per concept. A batch that is merely
  *cheaper per unit* but needs more units is not a win.
- `samples.txt` lists the three largest pages of each run — read a handful of
  topic pages to check that aspect sections are actually written, and that
  distinct subjects (a standard, a codec, a measurable quantity) were not
  merged into one page.

## Outputs

| File | Contents |
|---|---|
| `summary.md` | one table row per run |
| `result.json` | the same numbers plus `extract_s`, `generate_s`, `total_requests` |
| `concepts.json` | every concept each run's generation stage fetched, with its aspects — the topic-shape evidence |
| `samples.txt` | the three largest pages of each run |
| `vault-<run>/` | the scratch vault, kept so a number can be checked |

## Record

The verdict belongs on the two beads, with the corpus, model, `summary.md`
and the concept pool. The harness stays so the numbers can be reproduced.
