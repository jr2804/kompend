"""Config discovery and TOML loading, backed by :mod:`config_hierarchy`.

Discovery is delegated to a single :class:`config_hierarchy.Hierarchy` so the
file precedence rules (local overlays, parent walk-up, user scope) live in the
framework instead of being re-implemented here. TOML parsing is likewise the
framework's; this module only applies kompend's interpolation and string
normalisation policy on top of it.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

from config_hierarchy import ConfigFile, Hierarchy, Location, load

from kompend.core.keys import PATHS_WIKI_DIR, EnvVar
from kompend.core.paths import CONFIG_FILE, KOMP_DIR, PROJECT_CONFIG_FILE, VaultPaths

__all__ = [
    "discover_configs",
    "find_all_project_configs",
    "find_global_config",
    "find_project_config",
    "get_global_config_file",
    "get_project_config_file",
    "load_config_files",
    "load_toml",
    "wiki_dir_for_discovery",
]

# Explicit project files, ordered highest precedence first. Listing the nested
# local overlay explicitly makes `config_hierarchy` pick up
# `.kompend/config.local.toml`. The framework also derives hidden local
# variants such as `.kompend.local.toml`; `discover_configs` filters project
# entries back to this declared set so kompend's documented layout is exact.
_PROJECT_FILES: tuple[str, ...] = (
    str(Path(KOMP_DIR) / f"{Path(CONFIG_FILE).stem}.local.toml"),
    str(Path(KOMP_DIR) / CONFIG_FILE),
    f"{Path(PROJECT_CONFIG_FILE).stem}.local.toml",
    PROJECT_CONFIG_FILE,
)

# Basenames of the declared project files; hidden derived variants are dropped.
_PROJECT_BASENAMES: frozenset[str] = frozenset(Path(name).name for name in _PROJECT_FILES)

# Names that identify a *shared* config entry (as opposed to a local overlay).
_SHARED_PROJECT_NAMES: frozenset[str] = frozenset({CONFIG_FILE, PROJECT_CONFIG_FILE})


def load_toml(toml_file: Path) -> dict[str, Any]:
    """Load one TOML file into a nested dict.

    Missing files yield ``{}``. ``${VAR}`` and ``${VAR:-default}``
    interpolation is applied; an unset variable without a default is left
    verbatim (``strict=False``), matching kompend's historical behaviour.
    Malformed TOML raises :class:`config_hierarchy.HierarchyError` — a broken
    config is an error, never silently empty.
    """
    if not toml_file.is_file():
        return {}
    merged = load([toml_file], interpolate=True, strict=False)
    return _strip_strings_recursive(dict(merged.overlay().data))


def load_config_files(paths: list[Path]) -> list[ConfigFile]:
    """Load several config files in precedence order, normalising strings.

    ``paths`` must be ordered highest precedence first. Parsing happens in one
    framework call so a syntax error names the offending file exactly as the
    hierarchy does.
    """
    if not paths:
        return []
    merged = load(paths, interpolate=True, strict=False)
    return [ConfigFile(path=file.path, data=_strip_strings_recursive(dict(file.data))) for file in merged.files]


def _strip_strings_recursive(data: dict[str, Any]) -> dict[str, Any]:
    """Strip surrounding whitespace from every string leaf, recursively."""
    result: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, str):
            result[key] = value.strip()
        elif isinstance(value, dict):
            result[key] = _strip_strings_recursive(value)
        elif isinstance(value, list):
            result[key] = [item.strip() if isinstance(item, str) else _strip_strings_recursive(item) if isinstance(item, dict) else item for item in value]
        else:
            result[key] = value
    return result


def find_all_project_configs(start_dir: Path | None = None) -> list[Path]:
    """Return existing project config files, closest first."""
    return [loc.path for loc in discover_configs(start_dir) if loc.scope == "project"]


def get_project_config_file(start_dir: Path | None = None) -> Path:
    """Return the project config path, falling back to `.kompend/config.toml`."""
    return find_project_config(start_dir) or VaultPaths(start_dir).config_file


def find_project_config(start_dir: Path | None = None) -> Path | None:
    """Return the first existing *shared* project config, if any."""
    for loc in discover_configs(start_dir):
        if loc.scope == "project" and loc.path.name in _SHARED_PROJECT_NAMES:
            return loc.path
    return None


def find_global_config() -> Path | None:
    """Return the shared user config file, if it exists."""
    for loc in discover_configs():
        if loc.scope == "user" and loc.path.name == CONFIG_FILE:
            return loc.path
    return None


def discover_configs(start_dir: Path | None = None) -> list[Location]:
    """Return every existing config location, highest precedence first.

    Project entries come first (nearest ancestor first), followed by user and
    system scopes. Only existing files are returned, so the result is directly
    loadable.
    """
    cwd = VaultPaths(start_dir).base_dir
    return [loc for loc in _hierarchy().locations(cwd=cwd) if loc.path.is_file() and (loc.scope != "project" or loc.path.name in _PROJECT_BASENAMES)]


def get_global_config_file(create: bool = False) -> Path:
    """Return the user-scope config file, optionally creating its directory."""
    target = _hierarchy().writable_location("user")
    if target is None:  # pragma: no cover - the user scope always has a dir
        raise RuntimeError("config hierarchy has no writable user location")
    if create:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _hierarchy() -> Hierarchy:
    """Return kompend's hierarchy: project files, user XDG, system scope."""
    base = Hierarchy.for_app("kompend", project_files=_PROJECT_FILES)
    return replace(base, project_dirs=())


def wiki_dir_for_discovery(cli_overrides: dict[str, object] | None = None) -> Path:
    """Resolve the wiki directory used to start hierarchical discovery."""
    explicit = (cli_overrides or {}).get(PATHS_WIKI_DIR)
    if explicit is not None:
        return Path(str(explicit)).expanduser().resolve()
    env_value = os.environ.get(EnvVar.WIKI_DIR.value)
    if env_value:
        return Path(env_value).expanduser().resolve()
    return VaultPaths().base_dir
