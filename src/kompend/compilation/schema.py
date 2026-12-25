"""Pydantic models for LLM JSON output schemas.

Each model mirrors the JSON schema documented in the corresponding Jinja2
template under ``templates/compilation/``.  These serve three purposes:

1. **Documentation** — the expected LLM output shape lives in one place,
   not scattered across prompt templates and dict.get() call sites.
2. **Validation** — ``model_validate(data)`` catches wrong types and missing
   fields that ``isinstance(data, dict)`` misses.
3. **Foundation** — enables future integration with structured-output
   frameworks like ``instructor`` that require Pydantic models.

Usage::

    from kompend.compilation.schema import ExtractionOutput

    result = agent.run(deps)  # PydanticAI agent with output_type=ExtractionOutput
    assert isinstance(result, ExtractionOutput)
    # result.summary, result.entities[0].name, etc.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError

from kompend.core.utils.exceptions import LLMOutputError

__all__ = [
    "Concept",
    "Entity",
    "ExtractionOutput",
    "Finding",
    "GenerationOutput",
    "GenerationPage",
    "LLMOutputError",
    "ValidationError",
    "WicerDiagnoseOutput",
    "WicerEvalResult",
    "WicerEvaluateOutput",
    "WicerProbe",
    "WicerProbeOutput",
]


# ── Extraction (extraction_prompt.md.j2) ─────────────────────────────────


class Entity(BaseModel):
    """Named entity extracted from a source document."""

    name: str
    type: str = ""  # Author, Model, Dataset, Metric, Algorithm, System, Organization, Standard, Term
    context: str = ""


class Concept(BaseModel):
    """Key technical concept extracted from a source document.

    ``aspects`` carries the sub-parts of a topic when extraction runs at
    ``compile.llm.extraction_granularity = "topic"``: the concept is the
    topic page, and each aspect becomes one ``##`` section of it. At
    ``"aspect"`` granularity the list stays empty and every aspect is its own
    concept.
    """

    name: str
    definition: str = ""
    importance: str = ""
    aspects: list[str] = Field(default_factory=list)


class Finding(BaseModel):
    """Concrete result or claim from a source document."""

    claim: str
    evidence: str = ""


class ExtractionOutput(BaseModel):
    """LLM output schema for ``compilation/extraction_prompt.md.j2``.

    The extraction prompt asks the LLM to analyse a source text and return
    a JSON object with summary, entities, concepts, findings, and tags.
    """

    summary: str = ""
    entities: list[Entity] = Field(default_factory=list)
    concepts: list[Concept] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


# ── Generation (generation_agentic_prompt.md.j2) ─────────────────────────


class GenerationPage(BaseModel):
    """A single generated wiki page from the two-phase generation step."""

    title: str
    slug: str = ""
    content: str = ""
    provenance: list[str] = Field(default_factory=list)
    related: list[str] = Field(default_factory=list)
    kind: str = "concept"  # category: concept | entity | summary | comparison | configured extras


# Type coercion for small-model output (None→"", non-list→[], dict→slug
# extraction, non-dict filtering) is handled centrally by
# ``normalize_for_schema`` in ``llm/format.py``, called from ``salvage_json``
# and ``postprocess.repair_structured_response``.  No per-field validators here.


class GenerationOutput(BaseModel):
    """LLM output schema for ``compilation/generation_agentic_prompt.md.j2``.

    The generation prompt asks the LLM to produce one wiki page per concept,
    returned as ``{"pages": [...]}``.
    """

    pages: list[GenerationPage] = Field(default_factory=list)


# ── WiCER (wicer_*.md.j2) ────────────────────────────────────────────────


class WicerProbe(BaseModel):
    """A single Q&A probe generated from source text."""

    question: str
    answer: str = ""


class WicerProbeOutput(BaseModel):
    """LLM output schema for ``compilation/wicer_probe.md.j2``."""

    probes: list[WicerProbe] = Field(default_factory=list)


class WicerEvalResult(BaseModel):
    """Evaluation result for a single probe against the compiled wiki."""

    question: str = ""
    expected_answer: str = ""
    found_answer: str = ""
    correct: bool = False
    #: Correctness score 1-5 the judge assigned (1 = catastrophic: the
    #: answer is wrong or a critical fact is missing; 5 = fully correct and
    #: complete). The improvement gate reads it: a candidate whose scores
    #: regress is a regression even when the pass count holds. The default
    #: is the neutral middle, so a verdict that predates the field neither
    #: invents a catastrophe nor credits a perfect one.
    score: int = Field(default=3, ge=1, le=5)


class WicerEvaluateOutput(BaseModel):
    """LLM output schema for ``compilation/wicer_evaluate.md.j2``."""

    results: list[WicerEvalResult] = Field(default_factory=list)


class WicerDiagnoseOutput(BaseModel):
    """LLM output schema for ``compilation/wicer_diagnose.md.j2``."""

    critical_facts: list[str] = Field(default_factory=list)
