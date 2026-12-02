"""Selective removal of derived vault state.

``kompend purge`` removes what a compile produced, so a vault can be rebuilt
from its sources without touching the sources, the configuration or the user's
attachments. The package owns the plan (what a target removes) and the run
(removing it); the CLI and the MCP server only delegate here.
"""

from kompend.core.purge.plan import PurgePlan, PurgeTarget, build_plan, resolve_targets
from kompend.core.purge.run import PurgeResult, purge_vault

__all__ = [
    "PurgePlan",
    "PurgeResult",
    "PurgeTarget",
    "build_plan",
    "purge_vault",
    "resolve_targets",
]
