"""Argument types for ``kompend purge`` — the derived-state selectors."""

from __future__ import annotations

from typing import Annotated

from cyclopts import Parameter

from kompend.cli.args.common import PURGE_GROUP

PurgeSources = Annotated[
    bool,
    Parameter(
        name="--sources",
        help="Remove the parsed-document layer: parse cache, extracted figures, references and per-source tier state.",
        group=PURGE_GROUP,
        negative="",
    ),
]

PurgeCache = Annotated[
    bool,
    Parameter(
        name="--cache",
        help="Remove cached model answers and chunks — the layer that costs the most to recompute.",
        group=PURGE_GROUP,
        negative="",
    ),
]

PurgePages = Annotated[
    bool,
    Parameter(
        name="--pages",
        help="Remove the compiled wiki: generated pages, snapshot, provenance and review drafts.",
        group=PURGE_GROUP,
        negative="",
    ),
]

PurgeEmbeddings = Annotated[
    bool,
    Parameter(
        name="--embeddings",
        help="Remove the vector index over the compiled wiki ('kompend index' rebuilds it).",
        group=PURGE_GROUP,
        negative="",
    ),
]

PurgeMemory = Annotated[
    bool,
    Parameter(
        name="--memory",
        help="Remove query memory: the log and its semantic index.",
        group=PURGE_GROUP,
        negative="",
    ),
]

PurgeLogs = Annotated[
    bool,
    Parameter(
        name="--logs",
        help="Remove run history, the stage ledger and lint history.",
        group=PURGE_GROUP,
        negative="",
    ),
]

PurgeAll = Annotated[
    bool,
    Parameter(
        name="--all",
        help="Remove every derived layer listed above.",
        group=PURGE_GROUP,
        negative="",
    ),
]

PurgeDryRun = Annotated[
    bool,
    Parameter(
        name="--dry-run",
        help="Print the plan and remove nothing.",
        group=PURGE_GROUP,
        negative="",
    ),
]

PurgeYes = Annotated[
    bool,
    Parameter(
        name="--yes",
        help="Confirm the removal. Without it, a purge only prints its plan.",
        group=PURGE_GROUP,
        negative="",
    ),
]
