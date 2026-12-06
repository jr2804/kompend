"""Environment variable layer — read KOMP_* vars into a nested config dict."""

from __future__ import annotations

import os
from typing import Any, get_origin

from pydantic import TypeAdapter

from kompend.core.config.engine._schema import ENV_MAP, resolve_field_info
from kompend.core.utils.dicts import set_dot

__all__ = ["read_env_vars"]


def read_env_vars() -> dict[str, Any]:
    """Read ``KOMP_*`` env vars and return them as a nested config dict.

    Unset variables are omitted and unknown variables are ignored. List-typed
    keys accept a comma-separated string; boolean and numeric keys are coerced
    to their declared type.
    """
    result: dict[str, Any] = {}
    for dotted_key, env_name in ENV_MAP.items():
        raw = os.environ.get(env_name)
        if raw is None:
            continue
        set_dot(result, dotted_key, _coerce_env_value(raw, dotted_key))
    return result


def _coerce_env_value(raw: str, dotted_key: str) -> Any:
    """Coerce an env string for *dotted_key* without validating closed domains.

    Booleans, numbers and lists are converted eagerly so callers get the same
    types a TOML layer would produce. Other annotations (enums, models) stay
    strings: a bad value is reported by ``cfg.kompend`` validation with the
    full schema context, not as a bare coercion error at layer time.
    """
    value = raw.strip()
    info = resolve_field_info(dotted_key)
    annotation = info.annotation if info is not None else None
    if get_origin(annotation) is list:
        return [item.strip() for item in value.split(",") if item.strip()]
    if annotation in (bool, int, float):
        return TypeAdapter(annotation).validate_python(value)
    return value
