"""The pydantic-ai-backed embedding provider.

Lives apart from the import-light :mod:`kompend.rag.vector_store` module so
modules that only need vector-store protocols never pull pydantic-ai.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from pydantic_ai.providers import infer_provider

from kompend.llm.model_id import to_native_model_string
from kompend.llm.providers import build_endpoint_provider, native_provider_for, provider_configs
from kompend.rag.embedding_base import EmbeddingProvider
from kompend.rag.multimodal import MediaEmbeddingUnsupported, OllamaMediaEmbedder


class PydanticAIEmbeddingProvider(EmbeddingProvider):
    """Embedding via pydantic-ai's :class:`~pydantic_ai.Embedder`.

    Supports every embedding provider pydantic-ai ships (openai, ollama, google,
    cohere, bedrock, voyageai, sentence-transformers) plus custom
    ``[providers.<name>]`` endpoints. The model string uses ``provider:model`` or
    ``provider/model`` form.
    """

    def __init__(self, model_string: str, *, dim: int | None = None) -> None:
        self._model_string = to_native_model_string(model_string)
        self._embedder = build_embedder(self._model_string)
        self._dim: int | None = dim
        self._media: OllamaMediaEmbedder | None = None
        self._media_checked = False

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed("dimension probe"))
        return self._dim

    @property
    def model_id(self) -> str:
        """The model behind the vectors, in the ``provider/model`` config form."""
        provider, separator, model = self._model_string.partition(":")
        if not separator:
            return self._model_string
        return f"{provider}/{model}"

    def embed(self, text: str) -> list[float]:
        result = self._embedder.embed_documents_sync(text)
        vector = list(result.embeddings[0])
        if self._dim is None:
            self._dim = len(vector)
        return vector

    def embed_media(self, text: str, image: bytes) -> list[float]:
        """Embed text and one image jointly through Ollama's media endpoint."""
        if not self._media_checked:
            self._media = self._build_media_embedder()
            self._media_checked = True
        if self._media is None:
            raise MediaEmbeddingUnsupported(f"Embedding model '{self._model_string}' cannot embed images")
        return self._media.embed(text, image)

    def _build_media_embedder(self) -> OllamaMediaEmbedder | None:
        """The Ollama media embedder for this model, or ``None`` for other providers."""
        if not self._model_string.startswith("ollama:"):
            return None
        return OllamaMediaEmbedder(self._model_string.split(":", 1)[1])


def build_embedder(model_string: str) -> Any:
    """Build a pydantic-ai ``Embedder`` via native ``infer_embedding_model``.

    Accepts ``provider:model`` or ``provider/model`` and applies provider
    overrides from ``[providers.<name>]`` before delegating model selection to
    pydantic-ai.
    """
    pydantic_ai = import_module("pydantic_ai")
    embeddings = import_module("pydantic_ai.embeddings")
    native_ref = to_native_model_string(model_string)
    return pydantic_ai.Embedder(embeddings.infer_embedding_model(native_ref, provider_factory=_embed_provider_factory))


def _embed_provider_factory(name: str) -> Any:
    """Provider factory for ``infer_embedding_model`` honouring ``[providers.<name>]``."""
    cfg = provider_configs().get(name)
    if cfg is not None and cfg.base_url:
        return build_endpoint_provider(cfg.api_type, name=name, base_url=cfg.base_url, api_key=cfg.api_key)
    native = native_provider_for(name, cfg)
    if native is not None:
        return native
    return infer_provider(name)


def make_provider(
    embedding_model: str,
    dim: int | None = None,
) -> EmbeddingProvider:
    """Build an ``EmbeddingProvider`` for a ``provider:model`` or ``provider/model`` string."""
    return PydanticAIEmbeddingProvider(model_string=embedding_model, dim=dim)
