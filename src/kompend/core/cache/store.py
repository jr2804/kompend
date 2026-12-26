"""Content-addressed cache store with dependency tracking.

Entries live in the single ``.kompend/kompend.db`` store, in the ``chunks`` table
(the ``chunk`` layer) or the ``extractions`` table (every other layer, keyed by
``(layer, cache_key)``). The key is derived from the dependency hashes, so
identical inputs always map to the same row.

On lookup the store verifies that *every* stored dependency hash still matches
the caller-provided current hash.  If any dependency changed, the entry is
treated as a miss and the caller re-generates the value.

Concurrency
-----------
Different inputs write to different rows (different keys), so workers never
contend on the same entry.  Writes are idempotent upserts; the DB is opened
with WAL, so readers do not block the writer (see ``kompend.core.store``).
"""

from __future__ import annotations

import hashlib
import json
from base64 import b64decode, b64encode
from dataclasses import fields, is_dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, cast

from sqlalchemy import delete, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from kompend.core.models import (
    Chunk,
    CompiledWiki,
    DocumentElement,
    ElementType,
    ParsedDocument,
    ResolvedChunk,
    WikiNode,
)
from kompend.core.models.enums import (
    AssetField,
    AssetKind,
    CacheDeps,
    ChunkField,
    ChunkNodeField,
    ChunkTreeField,
    EdgeType,
    ExtractionField,
    MetadataField,
    NodeType,
    OkfField,
    StructuredField,
    WikiField,
)
from kompend.core.store import core_connection, open_store, vault_db_path
from kompend.core.store.tables import chunks, extractions
from kompend.core.utils.time import iso_local
from kompend.logging import get_logger
from kompend.types import CacheValue, JSONDict, JSONValue

# ponytail: registry-boundary (C2) — cache round-trips known dataclasses via
# JSON tags. Add new cacheable types here, or store to_dict() payloads instead.
_CACHE_DATACLASSES: dict[str, type] = {cls.__name__: cls for cls in (DocumentElement, ParsedDocument, Chunk, ResolvedChunk, WikiNode, CompiledWiki)}

#: Every ``StrEnum`` that can appear inside a cached dataclass. The codec
#: tags an enum by class name and raises on an unknown tag; a missing entry
#: therefore made a *readable* entry look like a miss, and the caller paid for
#: the work again. ``EdgeType`` reached the payload through ``CompiledWiki.edges``
#: and cost a 65-minute regeneration before it was registered here.
_CACHE_ENUMS: dict[str, type[StrEnum]] = {
    enum.__name__: enum
    for enum in (
        AssetField,
        AssetKind,
        CacheDeps,
        ChunkField,
        ChunkNodeField,
        ChunkTreeField,
        EdgeType,
        ElementType,
        ExtractionField,
        MetadataField,
        NodeType,
        OkfField,
        StructuredField,
        WikiField,
    )
}

#: Cache layer whose payloads are keyed only by ``cache_key`` (no layer column).
_CHUNK_LAYER: Final[str] = "chunk"

logger = get_logger(__name__)


class CacheStore:
    """Content-addressed cache with dependency validation.

    Cached values are serialized to JSON with explicit type tags for
    dataclasses, ``Path``, ``StrEnum``, ``bytes`` and ``tuple``.  This
    avoids ``pickle`` entirely while preserving the kompend model graph.

    Parameters
    ----------
    cache_dir:
        Cache directory used to locate the vault root (typically
        ``.kompend/cache/``), or the vault ``base_dir`` itself.
    base_dir:
        Vault root. When given (needed if *cache_dir* is overridden outside
        ``.kompend/``) it is used directly.
    """

    def __init__(self, cache_dir: Path, base_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir
        self._base_dir = base_dir
        self._db_path = vault_db_path(base_dir if base_dir is not None else cache_dir)

    def get(self, layer: str, deps: dict[str, str]) -> CacheValue | None:
        """Look up a cached value.

        Parameters
        ----------
        layer:
            Cache layer name (e.g. ``"chunk"``, ``"resolve"``,
            ``"extract"``).
        deps:
            Current dependency hashes for *every* input that the
            cached value depends on.  If any hash differs from the
            stored entry the cache is considered stale.

        Returns:
        -------
        The cached value, or ``None`` on miss / stale / error.
        """
        key = make_cache_key(deps)
        payload = self._read_payload(layer, key)
        if payload is None:
            return None

        try:
            decoded = decode_json(json.loads(payload))
            if not isinstance(decoded, dict):
                raise ValueError(f"Cache entry {layer}/{key} is not a JSON object")
        except Exception:
            # A payload that cannot be decoded is not a normal miss: the work
            # was already paid for and is now unreachable. Say so loudly, or
            # the next unregistered enum tag silently costs a full recompile.
            logger.warning(
                "Cache entry %s/%s is unreadable (%s) - treating as a miss; check that every enum in the payload is registered in _CACHE_ENUMS",
                layer,
                key,
                "see the traceback below",
                exc_info=True,
            )
            return None
        entry = cast("JSONDict", decoded)

        # Validate every stored dependency against the caller's current deps.
        stored_deps = entry.get("deps")
        if not isinstance(stored_deps, dict):
            raise ValueError(f"Cache entry {layer}/{key} has missing or malformed deps block")
        for dep_name, stored_hash in stored_deps.items():
            if deps.get(dep_name) != stored_hash:
                logger.debug("Cache dep mismatch %s/%s: %s changed", layer, key, dep_name)
                return None

        return entry.get("value")

    def get_dict(self, layer: str, deps: dict[str, str]) -> JSONDict | None:
        """Cached JSON-object payload, or ``None`` on miss.

        Raises ValueError when an entry exists but its payload is not a
        JSON object — that is a corrupt cache, not a miss.
        """
        value = self.get(layer, deps)
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError(f"Corrupt cache entry {layer}: payload is {type(value).__name__}, expected object")
        return cast("JSONDict", value)

    def get_as[T: object](self, layer: str, deps: dict[str, str], expected: type[T]) -> T | None:
        """Cached value validated against *expected*, or ``None`` on miss.

        Raises ValueError when an entry exists but holds a different type —
        that is a corrupt cache, not a miss.
        """
        value = self.get(layer, deps)
        if value is None:
            return None
        if not isinstance(value, expected):
            raise ValueError(f"Corrupt cache entry {layer}: payload is {type(value).__name__}, expected {expected.__name__}")
        return value

    def set(self, layer: str, deps: dict[str, str], value: CacheValue) -> None:
        """Store a value with its dependency hashes (idempotent upsert).

        Parameters
        ----------
        layer:
            Cache layer name.
        deps:
            Every input hash that the value depends on.  Must be the
            same dict that will be passed to :meth:`get` for lookup.
        value:
            Arbitrary Python object (JSON-serialised).
        """
        key = make_cache_key(deps)
        entry = {
            "key": key,
            "layer": layer,
            "deps": deps,
            "value": value,
            "created_at": iso_local(),
        }
        try:
            payload = json.dumps(encode_json(entry))
        except (TypeError, ValueError):
            # Cache write failure is non-fatal (next read is a miss), but make it visible.
            logger.warning("Cache write failed for %s/%s", layer, key, exc_info=True)
            return
        self._write_payload(layer, key, payload)
        logger.debug("Cache write OK layer=%s key=%s size=%d", layer, key, len(payload))

    def find_by_deps(
        self,
        layer: str,
        deps: dict[str, str],
        *,
        ignore: frozenset[str] = frozenset(),
    ) -> CacheValue | None:
        """Newest extraction-layer value matching *deps* except *ignore* keys.

        Migration seam for key shapes that dropped or renamed one dependency:
        every other dependency must still match and the remaining key set must
        be identical, so a match is never looser than the ignored dependency
        alone.
        """
        if layer == _CHUNK_LAYER or not self._db_path.exists():
            return None
        wanted = {key: value for key, value in deps.items() if key not in ignore}
        best: CacheValue | None = None
        best_created = ""
        with open_store(self._db_path) as conn, core_connection(conn) as core:
            rows = core.execute(select(extractions.c.payload).where(extractions.c.layer == layer)).fetchall()
        for row in rows:
            try:
                decoded = decode_json(json.loads(row.payload))
                if not isinstance(decoded, dict):
                    continue
                entry = cast("JSONDict", decoded)
            except Exception:
                logger.debug("Cache read error for %s - skipping row", layer, exc_info=True)
                continue
            stored_deps = entry.get("deps")
            if not isinstance(stored_deps, dict):
                continue
            if {k: v for k, v in stored_deps.items() if k not in ignore} != wanted:
                continue
            created = str(entry.get("created_at") or "")
            if best is None or created >= best_created:
                best = entry.get("value")
                best_created = created
        return best

    def load_layer(self, layer: str) -> list[CacheValue]:
        """Return every cached value for *layer* (dependency checks skipped).

        Consumers that need the whole layer rather than one keyed lookup
        (e.g. ``kompend organize`` reading all extractions) use this. A missing
        store yields an empty list; malformed rows are skipped.
        """
        if not self._db_path.exists():
            return []
        values: list[CacheValue] = []
        with open_store(self._db_path) as conn, core_connection(conn) as core:
            stmt = select(chunks.c.payload) if layer == _CHUNK_LAYER else select(extractions.c.payload).where(extractions.c.layer == layer)
            for row in core.execute(stmt).fetchall():
                try:
                    decoded = decode_json(json.loads(row.payload))
                except Exception:
                    logger.debug("Cache read error for %s - skipping row", layer, exc_info=True)
                    continue
                if isinstance(decoded, dict):
                    values.append(cast("JSONDict", decoded).get("value"))
        return values

    def has(self, layer: str, deps: dict[str, str]) -> bool:
        """Quick existence check — ``True`` if the row exists.

        .. note::

           This does **not** validate dependencies.  Use :meth:`get`
           when you need a correctness check.
        """
        return self._read_payload(layer, make_cache_key(deps)) is not None

    def invalidate(self, layer: str | None = None) -> None:
        """Delete cached entries.

        Parameters
        ----------
        layer:
            If given, only that layer is cleared.  ``None`` wipes every
            layer owned by this store (the ``chunk`` layer and all
            ``extractions`` layers).
        """
        with open_store(self._db_path) as conn, core_connection(conn) as core:
            if layer is None:
                core.execute(delete(chunks))
                core.execute(delete(extractions))
            elif layer == _CHUNK_LAYER:
                core.execute(delete(chunks))
            else:
                core.execute(delete(extractions).where(extractions.c.layer == layer))
        logger.debug("Cache invalidated: layer=%s", layer or "*")

    def _read_payload(self, layer: str, key: str) -> str | None:
        """Return the stored payload JSON for a layer/key, or ``None``."""
        if not self._db_path.exists():
            return None
        with open_store(self._db_path) as conn, core_connection(conn) as core:
            stmt = (
                select(chunks.c.payload).where(chunks.c.cache_key == key)
                if layer == _CHUNK_LAYER
                else (select(extractions.c.payload).where(extractions.c.layer == layer).where(extractions.c.cache_key == key))
            )
            row = core.execute(stmt).fetchone()
        return None if row is None else cast("str", row.payload)

    def _write_payload(self, layer: str, key: str, payload: str) -> None:
        """Upsert the payload JSON for a layer/key."""
        with open_store(self._db_path) as conn, core_connection(conn) as core:
            if layer == _CHUNK_LAYER:
                insert_stmt = sqlite_insert(chunks).values(cache_key=key, payload=payload)
                core.execute(
                    insert_stmt.on_conflict_do_update(
                        index_elements=[chunks.c.cache_key],
                        set_={"payload": insert_stmt.excluded.payload},
                    )
                )
            else:
                insert_stmt = sqlite_insert(extractions).values(layer=layer, cache_key=key, payload=payload)
                core.execute(
                    insert_stmt.on_conflict_do_update(
                        index_elements=[extractions.c.layer, extractions.c.cache_key],
                        set_={"payload": insert_stmt.excluded.payload},
                    )
                )


def encode_json(obj: object) -> JSONValue:  # noqa: PLR0911
    """Recursively encode cache values for JSON serialization.

    Dataclasses, ``Path``, ``StrEnum``, ``bytes`` and tuples are tagged so
    they can be reconstructed safely without ``pickle``.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        data = {f.name: encode_json(getattr(obj, f.name)) for f in fields(obj)}
        data["__dataclass__"] = type(obj).__name__
        return data
    if isinstance(obj, Path):
        return {"__path__": str(obj)}
    if isinstance(obj, StrEnum):
        return {"__enum__": type(obj).__name__, "value": str(obj)}
    if isinstance(obj, bytes):
        return {"__bytes__": b64encode(obj).decode("ascii")}
    if isinstance(obj, tuple):
        return {"__tuple__": [encode_json(v) for v in obj]}
    if isinstance(obj, dict):
        encoded: JSONDict = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Cannot encode cache dict with {type(k).__name__} key")
            encoded[k] = encode_json(v)
        return encoded
    if isinstance(obj, list):
        return [encode_json(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    raise TypeError(f"Cannot encode cache value of type {type(obj).__name__}")


def decode_json(obj: JSONValue) -> CacheValue:  # noqa: PLR0911
    """Recursively decode JSON values produced by ``_encode_json``."""
    if isinstance(obj, dict):
        if "__dataclass__" in obj:
            cls_name = obj.pop("__dataclass__")
            cls = _CACHE_DATACLASSES.get(cls_name)
            if cls is None:
                raise ValueError(f"Unknown dataclass tag: {cls_name}")
            decoded = {k: decode_json(v) for k, v in obj.items()}
            # Dataclass instances are first-class cache values by design; the
            # registry lookup erases the concrete type at the boundary.
            return cast("CacheValue", cls(**decoded))
        if "__path__" in obj:
            raw_path = obj["__path__"]
            if not isinstance(raw_path, str):
                raise ValueError(f"Bad __path__ payload: {type(raw_path).__name__}")
            return Path(raw_path)
        if "__enum__" in obj:
            enum_cls = _CACHE_ENUMS.get(obj["__enum__"])
            if enum_cls is None:
                raise ValueError(f"Unknown enum tag: {obj['__enum__']}")
            return enum_cls(obj["value"])
        if "__bytes__" in obj:
            raw_bytes = obj["__bytes__"]
            if not isinstance(raw_bytes, str):
                raise ValueError(f"Bad __bytes__ payload: {type(raw_bytes).__name__}")
            return b64decode(raw_bytes)
        if "__tuple__" in obj:
            raw_tuple = obj["__tuple__"]
            if not isinstance(raw_tuple, list):
                raise ValueError(f"Bad __tuple__ payload: {type(raw_tuple).__name__}")
            items: list[CacheValue] = [decode_json(v) for v in raw_tuple]
            return tuple(items)
        decoded_obj: dict[str, CacheValue] = {k: decode_json(v) for k, v in obj.items()}
        return decoded_obj
    if isinstance(obj, list):
        decoded_list: list[CacheValue] = [decode_json(v) for v in obj]
        return decoded_list
    return obj


def make_cache_key(deps: dict[str, str]) -> str:
    """Deterministic 16-char hex key from a sorted dependency dict.

    Two calls with the same deps (same keys and values, regardless of
    insertion order) produce the same key.
    """
    blob = json.dumps(deps, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
