"""Pytest configuration, fixtures, and shared narrowing helpers for kompend tests.

``as_obj`` / ``as_list`` exist because kompend's JSON types are precise recursive
unions on purpose (see ``kompend/types.py``): a payload read from LLM output, a
config file or a cache must be narrowed before use rather than silently
propagating ``Any``. In tests the expected shape is known, so narrowing is an
assertion — these helpers fail loudly if a payload is not what the test claims.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from kompend.core.env import EnvVar
from kompend.rag.embedding_base import EmbeddingProvider

#: ``KOMP_*`` variables the suite itself controls. The documented T2 command
#: (``tests/AGENTS.md``) sets ``KOMP_LLM_TRANSIENT_BACKOFF=0`` so a retry path
#: under test does not really sleep — that is part of the contract, not a leak.
_PRESERVED_ENV_VARS = frozenset({EnvVar.LLM_TRANSIENT_BACKOFF.value})

_test_dir = Path(__file__).parent
_data_dir = _test_dir / "data"


class DeterministicTestEmbeddingProvider(EmbeddingProvider):
    """Deterministic hash-based embedding for tests only.

    NOT semantically meaningful — same text always produces the same vector.
    Lives in test code, never in production. Replaces the old HashEmbeddingProvider.
    """

    def __init__(self, dim: int = 384) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vec = [(digest[i % 32] - 128) / 128.0 for i in range(self._dim)]
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec] if norm > 0 else vec


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test from a throwaway directory.

    The CLI resolves state from the working directory when no ``--wiki-dir``
    is passed, so one stray ``kompend init`` with a relative target once made
    the repository root a vault, and the run log then grew
    ``.kompend/kompend.db`` there on every subsequent test run. This prevents
    that (``guard_repo_root_vault`` below only detects it, and stays silent
    when the stray folder already existed at session start). A test that
    needs a specific directory chdirs itself — its own ``monkeypatch.chdir``
    simply overrides this one.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _isolate_global_config(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read the developer's real ``~/.config/kompend`` or parsecraft config.

    The CLI layers a global config under every explicit path, so a stale key
    there (a pre-rename ``compile.llm.timeout``, say) leaks a migration warning
    into a command's output and fails assertions that have nothing to do with
    configuration. ``find_global_config`` honours ``XDG_CONFIG_HOME``; parsecraft
    reads its global file home-relative and ignores XDG, so its config seam is
    patched to an empty directory too.
    """
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("xdg-config")))
    parsecraft_config_dir = tmp_path_factory.mktemp("parsecraft-config")
    parsecraft_config_file = parsecraft_config_dir / "config.toml"
    monkeypatch.setattr("parsecraft.cli.config.global_config_path", lambda: parsecraft_config_file)
    monkeypatch.setattr("parsecraft.cli.config.config_root", lambda: parsecraft_config_dir)
    monkeypatch.setattr("parsecraft.paths.config_root", lambda: parsecraft_config_dir)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strip ambient ``KOMP_*`` and ``PARSECRAFT_*`` variables before every test.

    Config resolution reads the environment, so the developer's shell decided
    whether the suite passed: with ``KOMP_LLM_DEFAULT_MODEL`` unset, five tests
    failed (the pipeline refuses an empty default model); with it set, three
    *other* tests failed (the env alias outranks the project TOML for
    ``compile.llm.default_model``). No shell could make the suite green.

    A test that needs a variable sets it itself, with ``monkeypatch`` — the
    canonical pattern (``tests/unit/test_notes.py``). What is removed here is
    the ambient noise, which no test may depend on.
    """
    for name in list(os.environ):
        if name.startswith(("KOMP_", "PARSECRAFT_")) and name not in _PRESERVED_ENV_VARS:
            monkeypatch.delenv(name, raising=False)


def as_obj(value: object) -> dict[str, Any]:
    """Narrow *value* to a JSON object, asserting it is one."""
    assert isinstance(value, dict), f"expected a JSON object, got {type(value).__name__}"
    return value


def as_list(value: object) -> list[Any]:
    """Narrow *value* to a JSON array, asserting it is one."""
    assert isinstance(value, list), f"expected a JSON array, got {type(value).__name__}"
    return value


def as_float(value: object) -> float:
    """Narrow *value* to a number, asserting it is one."""
    assert isinstance(value, (int, float)), f"expected a number, got {type(value).__name__}"
    return float(value)


def as_str(value: object) -> str:
    """Narrow *value* to a string, asserting it is one."""
    assert isinstance(value, str), f"expected a string, got {type(value).__name__}"
    return value


def make_tmp_vault() -> Path:
    """Return an absolute throwaway vault root.

    Store-backed ``PipelineConfig``s must not carry a CWD-relative
    ``source_dir``/``output_dir`` — that would resolve the vault DB against the
    process CWD and scatter ``.kompend/`` state into the repository root.
    """
    return Path(tempfile.mkdtemp(prefix="kompend-vault-"))


@pytest.fixture(scope="session", autouse=True)
def guard_repo_root_vault() -> Iterator[None]:
    """Fail if the suite scatters ``.kompend/`` state into the repository root.

    A store-backed config (or store) handed a CWD-relative path resolves its DB
    against the process CWD and writes ``<repo>/.kompend/kompend.db``. That happened
    once (a ``PipelineConfig`` with ``source_dir=Path(".")``); this guard keeps
    it fixed. ``make_tmp_vault()`` is the correct root for any such config.
    """
    stray = _test_dir.parent / ".kompend"
    pre_existing = stray.exists()
    yield
    if not pre_existing and stray.exists():
        msg = (
            f"The test suite created {stray} — a store-backed config got a CWD-relative "
            f"path. Use make_tmp_vault() for PipelineConfig source_dir/output_dir "
            f"(and any other vault root handed to a store)."
        )
        raise AssertionError(msg)


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Return the path to the test data directory."""
    return _data_dir


@pytest.fixture(scope="session")
def source_pdfs(sources_dir: Path) -> list[Path]:
    """Return sorted list of PDF files in the test corpus."""
    if not sources_dir.exists():
        return []
    return sorted(sources_dir.glob("*.pdf"))


@pytest.fixture(scope="session")
def sources_dir() -> Path:
    """Return the path to ``tests/data/sources/`` (local PDF/DOCX samples)."""
    return _data_dir / "sources"


@pytest.fixture(scope="session")
def test_urls() -> list[str]:
    """Return URLs from ``tests/data/sources/urls.txt`` (one per line, ``#`` comments)."""
    urls_file = _data_dir / "sources" / "urls.txt"
    if not urls_file.exists():
        return []
    lines = urls_file.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


@pytest.fixture
def example_wiki_cache(request: pytest.FixtureRequest) -> Path:
    """Create and return the ``example-wiki/`` cache subdirectory.

    Uses ``request.config.cache.mkdir()`` — the official pytest Cache API.
    The cache root is configured via ``cache_dir`` in ``pyproject.toml``.
    """
    return Path(str(request.config.cache.mkdir("example-wiki")))
