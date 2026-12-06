"""Configuration engine — 6-layer precedence with provenance tracking.

The file hierarchy, discovery, TOML parsing, and layer merging are provided by
``config_hierarchy``; the modules below add kompend's schema, provenance, and
migration rules around it.

Sub-modules (load in dependency order):
1. _schema — DEFAULTS, env map, validation
2. _env — env var reading coerced through the schema
3. _loading — hierarchy discovery and TOML loading
4. _precedence — layer merge, resolve, provenance
5. _overlay — config mutation helpers
"""

# Import in dependency order to avoid circular-ish chains.
# _schema has no engine deps → _env needs _schema → _loading has no engine deps
# → _precedence needs _schema, _env, _loading → _overlay needs _loading, _schema
#
# Generic dict helpers live in kompend.core.utils.dicts.
from kompend.core.config.engine._check import (
    STATUS_DEPRECATED,
    STATUS_ERROR,
    STATUS_MODIFIED,
    STATUS_OK,
    STATUS_REMOVED,
    ConfigCheckEntry,
    ConfigCheckReport,
    check_config_file,
    check_config_files,
)
from kompend.core.config.engine._env import read_env_vars
from kompend.core.config.engine._loading import (
    find_all_project_configs,
    find_global_config,
    find_project_config,
    get_global_config_file,
    get_project_config_file,
    load_toml,
)
from kompend.core.config.engine._overlay import set_config_file_value
from kompend.core.config.engine._precedence import (
    REDACTED_VALUE,
    ConfigSource,
    ResolvedConfig,
    redact_config_value,
    resolve_config,
)
from kompend.core.config.engine._schema import (
    DEFAULTS,
    coerce_config_value,
    validate_config_key,
)
from kompend.core.utils.dicts import deep_merge, flat_keys, get_dot, set_dot

__all__ = [
    "DEFAULTS",
    "REDACTED_VALUE",
    "STATUS_DEPRECATED",
    "STATUS_ERROR",
    "STATUS_MODIFIED",
    "STATUS_OK",
    "STATUS_REMOVED",
    "ConfigCheckEntry",
    "ConfigCheckReport",
    "ConfigSource",
    "ResolvedConfig",
    "check_config_file",
    "check_config_files",
    "coerce_config_value",
    "deep_merge",
    "find_all_project_configs",
    "find_global_config",
    "find_project_config",
    "flat_keys",
    "get_dot",
    "get_global_config_file",
    "get_project_config_file",
    "load_toml",
    "read_env_vars",
    "redact_config_value",
    "resolve_config",
    "set_config_file_value",
    "set_dot",
    "validate_config_key",
]
