"""Unified configuration system for kompend.

Precedence (highest wins):

1. CLI flags           - explicit per-invocation overrides
2. Project config      - per ancestor, ``.kompend/config.local.toml``,
                         ``.kompend/config.toml``, ``kompend.local.toml``,
                         ``kompend.toml``, walking up from the start directory
3. User config         - ``~/.config/kompend/config.toml`` (honours ``XDG_CONFIG_HOME``)
4. Shell env vars      - ``KOMP_*`` fallback below project and user config
5. System config       - ``/etc/kompend/config.toml`` when present
6. Built-in defaults   - hard-coded in :data:`DEFAULTS`

Config files are TOML; discovery and merging come from ``config_hierarchy``.
All implementation lives in :mod:`kompend.core.config.engine`; this module
re-exports the public API.
"""

from kompend.core.config.engine import (  # noqa: F401
    DEFAULTS,
    REDACTED_VALUE,
    STATUS_DEPRECATED,
    STATUS_ERROR,
    STATUS_MODIFIED,
    STATUS_OK,
    STATUS_REMOVED,
    ConfigCheckEntry,
    ConfigCheckReport,
    ConfigSource,
    ResolvedConfig,
    check_config_file,
    check_config_files,
    coerce_config_value,
    deep_merge,
    find_all_project_configs,
    find_global_config,
    find_project_config,
    flat_keys,
    get_dot,
    get_global_config_file,
    get_project_config_file,
    load_toml,
    read_env_vars,
    redact_config_value,
    resolve_config,
    set_config_file_value,
    set_dot,
    validate_config_key,
)
