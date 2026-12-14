"""Pilot: extraction granularity (aspect vs topic) x concepts_per_segment (6 vs 12).

Answers two beads with one experiment, because the knobs are orthogonal:

- knox-hi4m.2 - does the topic shape work? Detected without reading every page:
  the share of fetched concepts that carry a non-empty ``aspects`` list, the
  mean aspects per topic, and the page count against the aspect baseline.
- knox-e4u7 - should a unit own 6 or 12 concepts? Measured as pages per hour,
  requests per page, holes and halvings at each batch size, under the same
  granularity and model.

Each combination runs in its own scratch vault: extraction caches and step
transcripts are per vault, so runs cannot contaminate each other. The source
document is copied in; nothing in the repository or in the user's vault is
touched.

Usage:
    uv run python tools/spike_granularity_batch/run_spike.py \
        --source D:/SVN/Projects/Tech/pyvas/wiki/sources/26254-j10.docx \
        --model rusting-strata/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS \
        [--workdir <scratch dir>] [--runs aspect:12,aspect:6,topic:12,topic:6]

The script prints a table and writes ``result.json``, ``summary.md`` and the
sample pages it measures into the work directory. It runs the real pipeline -
LLM calls included - exactly as the CLI does; it never reimplements a stage.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from kompend.compilation.schema import GenerationOutput

#: The CLI entry point, invoked through this interpreter so the harness uses
#: the same environment as the pipeline it measures.
_CLI: Final[list[str]] = [sys.executable, "-c", "from kompend.cli.launch import main; main()"]

#: Log lines the counters read. Each name is the wording the pipeline logs.
_PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    "halvings": re.compile(r"re-queued as 2 sub-units"),
    "holes": re.compile(r"budget-exhausted|budget-skipped"),
    "resets": re.compile(r"conversation reset"),
    "budget_failures": re.compile(r"request_budget"),
    "generating": re.compile(r"agentic generation [—–-] (\d+) concept\(s\), (\d+) segment\(s\)"),
}

#: The compile summary: ``compile done — N source(s) → N concept(s) in Xs (extract a, generate b)``.
_DONE: Final[re.Pattern[str]] = re.compile(
    r"compile done [—–-] (\d+) source\(s\) → (\d+) concept\(s\) in [\d.]+s \(extract ([\d.]+)s, generate ([\d.]+)s\)"
)

#: Wiki pages that are not a concept page, so the page-length mean ignores them.
_NON_CONTENT_PAGES: Final[frozenset[str]] = frozenset({"index.md", "log.md", "references.md"})

#: One pass of one unit: ``<conversation>-<unit>-aNNpNN``.
_PASS_SUFFIX: Final[re.Pattern[str]] = re.compile(r"-a\d+p\d+$")


def main() -> int:
    args = _parse_args()
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    source = Path(args.source)
    if not source.is_file():
        raise SystemExit(f"source not found: {source}")

    results: list[dict[str, Any]] = []
    for spec in args.runs.split(","):
        granularity, per_segment = _parse_run(spec)
        label = f"{granularity}-{per_segment}"
        print(f"\n=== {label} ===", flush=True)
        vault = workdir / f"vault-{label}"
        _prepare_vault(vault, source)
        started = time.time()
        log = _compile(vault, granularity, per_segment, args)
        elapsed = time.time() - started
        result = _measure(label, vault, log, elapsed, granularity, per_segment)
        results.append(result)
        print(_row(result), flush=True)

    _write_outputs(workdir, results, args)
    _print_table(results)
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="one document to compile (copied into each scratch vault)")
    parser.add_argument("--model", required=True, help="provider/model string, e.g. rusting-strata/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS")
    parser.add_argument("--workdir", default="tools/spike_granularity_batch/work", help="scratch root for vaults and results")
    parser.add_argument(
        "--runs",
        default="aspect:12,aspect:6,topic:12,topic:6",
        help="comma-separated granularity:concepts_per_segment pairs",
    )
    parser.add_argument("--reasoning", default="low", help="compile.llm.reasoning_effort for every run")
    parser.add_argument(
        "--config-set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra --set for every run (repeatable), e.g. compile.embedding.model=ollama/embeddinggemma-2:440m",
    )
    return parser.parse_args()


def _parse_run(spec: str) -> tuple[str, int]:
    """``granularity:concepts_per_segment`` -> its two values."""
    granularity, _, per_segment = spec.strip().partition(":")
    if granularity not in ("aspect", "topic"):
        raise SystemExit(f"unknown granularity in run spec: {spec!r}")
    try:
        return granularity, int(per_segment)
    except ValueError as exc:
        raise SystemExit(f"concepts_per_segment must be an integer in run spec: {spec!r}") from exc


def _prepare_vault(vault: Path, source: Path) -> None:
    """Create a fresh vault holding only *source*.

    The model and every other setting travel as --set on the command line, so
    the generated config is never edited (a second [compile.llm] table would be
    invalid TOML).
    """
    if vault.exists():
        shutil.rmtree(vault)
    subprocess.run([*_CLI, "init", "--target", str(vault)], check=True, capture_output=True, text=True)
    sources = vault / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, sources / source.name)


def _compile(vault: Path, granularity: str, per_segment: int, args: argparse.Namespace) -> Path:
    """Run the real CLI; return the run log it names."""
    settings = [
        f"compile.llm.default_model={args.model}",
        f"compile.llm.extraction_granularity={granularity}",
        f"compile.budget.concepts_per_segment={per_segment}",
        f"compile.llm.reasoning_effort={args.reasoning}",
        *args.config_set,
    ]
    command = [*_CLI, "-w", str(vault), "compile"]
    for setting in settings:
        command.extend(["--set", setting])
    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    combined = (completed.stdout or "") + (completed.stderr or "")
    if completed.returncode != 0:
        tail = "\n".join(combined.strip().splitlines()[-10:])
        print(f"  run exited {completed.returncode}; tail:\n{tail}", flush=True)
    match = re.search(r"Full log:\s*(.+)", combined)
    if not match:
        raise SystemExit("no run log named by the CLI; output tail:\n" + "\n".join(combined.splitlines()[-12:]))
    log = Path(match.group(1).strip())
    return log if log.is_absolute() else (Path.cwd() / log)


def _measure(label: str, vault: Path, log: Path, elapsed: float, granularity: str, per_segment: int) -> dict[str, Any]:
    """Everything one run's numbers come from: the log, the store, the vault."""
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    counters = {name: len(pattern.findall(text)) for name, pattern in _PATTERNS.items()}
    started = {int(value) for value in re.findall(r"agentic segment (\d+)/", text)}
    generation = _PATTERNS["generating"].search(text)
    concepts, segments = (int(generation.group(1)), int(generation.group(2))) if generation else (0, 0)

    pages_dir = vault / "wiki"
    page_files = sorted(pages_dir.rglob("*.md")) if pages_dir.is_dir() else []
    content_files = [path for path in page_files if path.name not in _NON_CONTENT_PAGES]
    page_chars = [len(path.read_text(encoding="utf-8", errors="replace")) for path in content_files]
    done = _DONE.search(text)

    transcripts = _read_transcripts(vault)
    # One unit may run several passes; the last validated submission is the
    # unit's output, so the unit's page count is the largest one it returned.
    pages_by_unit: dict[str, int] = {}
    requests_by_unit: dict[str, int] = {}
    for entry in transcripts:
        unit = entry["unit"]
        pages_by_unit[unit] = max(pages_by_unit.get(unit, 0), entry["pages"])
        requests_by_unit[unit] = requests_by_unit.get(unit, 0) + entry["requests"]
    validated_pages = sum(pages_by_unit.values())
    total_requests = sum(requests_by_unit.values())
    aspect_share = _aspect_share(vault)
    return {
        "label": label,
        "granularity": granularity,
        "concepts_per_segment": per_segment,
        "elapsed_s": round(elapsed),
        "extract_s": round(float(done.group(3))) if done else 0,
        "generate_s": round(float(done.group(4))) if done else 0,
        "concepts": concepts,
        "segments": segments,
        "units_started": max(started) if started else len(pages_by_unit),
        "units_finished": sum(1 for pages in pages_by_unit.values() if pages),
        "pages_generated": validated_pages,
        "pages_on_disk": len(page_files),
        "mean_page_chars": round(statistics.mean(page_chars)) if page_chars else 0,
        "pages_per_hour": round(validated_pages / (elapsed / 3600), 1) if elapsed else 0,
        "mean_requests_per_unit": round(statistics.mean(requests_by_unit.values()), 1) if requests_by_unit else 0,
        "mean_pages_per_unit": round(statistics.mean(pages_by_unit.values()), 1) if pages_by_unit else 0,
        "requests_per_page": round(total_requests / validated_pages, 2) if validated_pages else 0,
        "total_requests": total_requests,
        "topics_with_aspects": aspect_share["share"],
        "mean_aspects_per_topic": aspect_share["mean_aspects"],
        "distinct_concepts_seen": aspect_share["concepts"],
        "concept_names": aspect_share["names"],
        "counters": counters,
        "log": str(log),
    }


def _read_transcripts(vault: Path) -> list[dict[str, Any]]:
    """Per run (pass): requests and produced pages, from the step store."""
    db = vault / ".kompend" / "steps.db"
    if not db.is_file():
        return []
    connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    entries: list[dict[str, Any]] = []
    for row in connection.execute("select run_id from runs order by started_at"):
        run_id = row["run_id"]
        requests = connection.execute(
            "select count(*) from events where run_id=? and kind='model_request_started'", (run_id,)
        ).fetchone()[0]
        research = connection.execute(
            "select count(*) from events where run_id=? and kind='tool_call_started' "
            + "and tool_name in ('search_sources','read_source_window')",
            (run_id,),
        ).fetchone()[0]
        entries.append(
            {
                "run_id": run_id,
                "unit": _PASS_SUFFIX.sub("", run_id),
                "requests": requests,
                "research_calls": research,
                "pages": _pages_returned(connection, run_id),
            }
        )
    connection.close()
    return entries


def _pages_returned(connection: sqlite3.Connection, run_id: str) -> int:
    """Pages one pass submitted, validated as the pipeline validates them.

    The raw ``final_result`` arguments are not trustworthy: a model that emits
    its call as prose gets its text reparsed into a dict whose keys are
    sentences (run cff0b133 territory). ``GenerationOutput.model_validate`` is
    the same check the pipeline applies through ``extract_final_output``, so a
    junk submission counts as zero pages here exactly as it does there.
    """
    best = 0
    rows = connection.execute(
        "select m.message from snapshot_message_refs r "
        + "join snapshots s on s.seq = r.snapshot_seq "
        + "join snapshot_messages m on m.sha256 = r.sha256 where s.run_id=?",
        (run_id,),
    )
    for (payload,) in rows:
        if "final_result" not in payload:
            continue
        try:
            message = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for part in message.get("parts", []):
            if part.get("part_kind") != "tool-call" or part.get("tool_name") != "final_result":
                continue
            arguments = part.get("args")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if not isinstance(arguments, dict):
                continue
            try:
                output = GenerationOutput.model_validate(arguments)
            except ValidationError:
                continue
            best = max(best, len(output.pages))
    return best


def _aspect_share(vault: Path) -> dict[str, Any]:
    """How many fetched concepts carry aspects, and what the concept pool is.

    Reads the ``fetch_concepts`` tool returns of the run. The share alone does
    NOT prove the topic shape: the extractor fills ``aspects`` even at
    ``aspect`` granularity (measured on the smoke document), so the real
    discriminators are the concept names and the page count. The share says
    whether a *topic* run actually grouped anything; the names say whether it
    grouped the right things.
    """
    db = vault / ".kompend" / "steps.db"
    if not db.is_file():
        return {"share": 0.0, "mean_aspects": 0.0, "concepts": 0, "names": {}}
    connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    seen: dict[str, list[str]] = {}
    for (payload,) in connection.execute("select message from snapshot_messages"):
        if "fetch_concepts" not in payload:
            continue
        try:
            message = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for part in message.get("parts", []):
            if part.get("part_kind") != "tool-return" or part.get("tool_name") != "fetch_concepts":
                continue
            content = part.get("content")
            if isinstance(content, list):
                content = "".join(
                    str(chunk.get("content", "")) if isinstance(chunk, dict) else str(chunk) for chunk in content
                )
            try:
                batch = json.loads(content or "[]")
            except (json.JSONDecodeError, TypeError):
                continue
            for concept in batch if isinstance(batch, list) else []:
                name = str(concept.get("name", "")).strip()
                if name and name not in seen:
                    seen[name] = [str(aspect) for aspect in concept.get("aspects") or []]
    connection.close()
    if not seen:
        return {"share": 0.0, "mean_aspects": 0.0, "concepts": 0, "names": {}}
    with_aspects = sum(1 for aspects in seen.values() if aspects)
    return {
        "share": round(with_aspects / len(seen), 2),
        "mean_aspects": round(statistics.mean(len(aspects) for aspects in seen.values()), 1),
        "concepts": len(seen),
        "names": seen,
    }


def _row(result: dict[str, Any]) -> str:
    counters = result["counters"]
    return (
        f"  pages={result['pages_generated']:>4} on-disk={result['pages_on_disk']:>4} "
        f"units={result['units_finished']}/{result['units_started']:<3} "
        f"pages/h={result['pages_per_hour']:>7} req/page={result['requests_per_page']:>5} "
        f"concepts={result['distinct_concepts_seen']:>4} with-aspects={result['topics_with_aspects']:.0%} "
        f"halvings={counters['halvings']} holes={counters['holes']} resets={counters['resets']} "
        f"{result['elapsed_s']}s"
    )


def _table(results: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| run | pages | on disk | units | pages/h | req/page | concepts | with aspects | halvings | holes | resets | wall |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        counters = result["counters"]
        lines.append(
            f"| {result['label']} | {result['pages_generated']} | {result['pages_on_disk']} | "
            f"{result['units_finished']}/{result['units_started']} | {result['pages_per_hour']} | "
            f"{result['requests_per_page']} | {result['distinct_concepts_seen']} | "
            f"{result['topics_with_aspects']:.0%} | {counters['halvings']} | {counters['holes']} | "
            f"{counters['resets']} | {result['elapsed_s']}s |"
        )
    return lines


def _write_outputs(workdir: Path, results: list[dict[str, Any]], args: argparse.Namespace) -> None:
    payload = {"source": args.source, "model": args.model, "reasoning": args.reasoning, "runs": results}
    (workdir / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (workdir / "summary.md").write_text("\n".join(_table(results)) + "\n", encoding="utf-8")
    pools = {result["label"]: result.get("concept_names", {}) for result in results}
    (workdir / "concepts.json").write_text(json.dumps(pools, indent=2), encoding="utf-8")
    samples: list[str] = []
    for result in results:
        wiki = workdir / f"vault-{result['label']}" / "wiki"
        pages = sorted(wiki.rglob("*.md"), key=lambda path: path.stat().st_size, reverse=True)[:3] if wiki.is_dir() else []
        samples.extend(str(page) for page in pages)
    if samples:
        (workdir / "samples.txt").write_text("\n".join(samples) + "\n", encoding="utf-8")


def _print_table(results: list[dict[str, Any]]) -> None:
    print()
    for line in _table(results):
        print(line)


if __name__ == "__main__":
    raise SystemExit(main())