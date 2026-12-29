"""Decision-model vocabulary and configuration helpers.

A decision model is an ordinary kompend agent (:mod:`kompend.agents.decision`)
backed by any model that can answer typed questions. TypeSafe's Jev is one
provider (``typesafe/jev-latest``); Ollama serves decision models too
(``ollama/clef``), and so do other providers. The model is therefore named
exactly like every other model in kompend - a ``provider/model`` string whose
credentials and base URL come from the ``[providers.*]`` blocks - instead of
through a hardcoded provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, Field

from kompend.core.config._configs import DecisionConfig


class DecisionState(StrEnum):
    """How the decision sidecar contributed to one judgement call.

    Three states, because "no verdict" is ambiguous: a caller that cannot
    tell "not configured" from "configured but dead" cannot tell a clean
    run from an outage either. ``ANSWERED`` carries a verdict; the other
    two carry no verdict and different remedies (keep the deterministic
    path vs degrade the run and say so).
    """

    ANSWERED = "answered"
    NOT_CONFIGURED = "not_configured"
    UNAVAILABLE = "unavailable"


class ErrorAction(StrEnum):
    """What to do with a failed unit of work."""

    RETRY = "retry"
    SKIP = "skip"
    ABORT = "abort"


class FigureRelevanceVerdict(StrEnum):
    """What a figure is worth to the corpus.

    Three answers, one question: the gate asks whether the figure carries
    information a reader needs. ``INFORMATIVE`` — worth a caption and worth
    keeping. ``DECORATIVE`` — a logo, rule, icon or blank frame: not worth a
    caption, and not worth a corpus page of its own. ``MARGINAL`` — a figure
    that carries *some* information but not enough to justify its own corpus
    entry (a repeated illustration, a decorative-but-labelled graphic): it is
    kept and captioned, but never promoted to a stub page of its own.
    """

    INFORMATIVE = "informative"
    DECORATIVE = "decorative"
    MARGINAL = "marginal"


class QueryIntentVerdict(StrEnum):
    """What a user query is asking for.

    The vocabulary mirrors :class:`kompend.search.classifier.QueryIntent`: the
    regex classifier and the decision model answer the same question, so one
    pair of enums keeps both branches comparable.
    """

    KNOWLEDGE = "knowledge"
    GREETING = "greeting"
    GRATITUDE = "gratitude"
    HELP = "help"
    OFFTOPIC = "offtopic"


@dataclass(frozen=True)
class ErrorActionOutcome:
    """What the decision model said about a failed call, and whether it spoke."""

    state: DecisionState
    action: ErrorAction | None = None  #: set only when ``state`` is ANSWERED.


@dataclass(frozen=True)
class UnitAdaptationOutcome:
    """What the decision model said about a declined unit, and whether it spoke."""

    state: DecisionState
    decision: ErrorDecision | None = None  #: set only when ``state`` is ANSWERED.


@dataclass(frozen=True)
class ConceptMergeOutcome:
    """What the decision model said about one borderline concept pair.

    ``same_concept`` is ``None`` unless ``state`` is ``ANSWERED``: an
    unavailable judgement never promotes a borderline pair to a merge.
    """

    state: DecisionState
    same_concept: bool | None = None


@dataclass(frozen=True)
class NavigationOutcome:
    """What the decision model said about one piece of a document, and whether it spoke.

    ``verdict`` is ``None`` unless ``state`` is ``ANSWERED``: an unjudged piece is
    not a negative one, and a caller that confuses the two silently drops content.
    """

    state: DecisionState
    verdict: bool | None = None


@dataclass(frozen=True)
class RefinementGateOutcome:
    """What the decision model said about a borderline refinement candidate.

    ``accept`` is ``None`` unless ``state`` is ``ANSWERED``: an unavailable
    adjudication never accepts a candidate — the improvement gate then keeps
    the baseline (fail closed), exactly as it does for a deterministic tie.
    """

    state: DecisionState
    accept: bool | None = None


class ErrorDecision(BaseModel):
    """A decision model's verdict on a failed pipeline step."""

    action: ErrorAction = Field(description="What the pipeline should do next with the failed unit of work.")
    shrink: bool = Field(
        default=False,
        description="Retry the unit at half size. Only the generation shrink loop reads this; every other caller ignores it.",
    )


class ConceptMergeDecision(BaseModel):
    """A decision model's verdict on a borderline concept pair.

    One boolean, like every judge verdict: the grammar carries one narrow
    answer per request. ``same_concept`` is true only when both entries name
    the same concept and should be one page.
    """

    same_concept: bool = Field(
        description=(
            "True when both entries name the same concept and belong on one page - the same notion, "
            "an acronym and its expansion, a synonym or a rename. False for distinct concepts, "
            "neighbouring methods or tools, sibling parameters, or entries of different entity types."
        )
    )


class ConceptClusterDecision(BaseModel):
    """A decision model's verdict on a cluster of similar concept entries.

    One boolean, like every judge verdict: the grammar carries one narrow
    answer per request. ``one_page`` is true when the cluster's entries should
    share one coarse page as one topic family - the concept merge prefers
    fewer, coarser categories over many near-duplicate pages.
    """

    one_page: bool = Field(
        description=(
            "True when these entries should share one page as one coarse topic family: alternative "
            "names, acronyms and expansions, synonyms, renames, or closely related variants and "
            "aspects of the same concept. Prefer grouping closely related entries - fewer, coarser "
            "categories are preferred over many near-duplicate pages. False only when the entries "
            "belong to clearly different topics."
        )
    )


class RefinementGateDecision(BaseModel):
    """A decision model's verdict on a borderline refinement candidate.

    One boolean, like every judge verdict: the grammar carries one narrow
    answer per request. ``accept`` is true only when the metrics show the
    candidate is worth keeping despite their mixed signals — the deterministic
    gate already accepted strict improvements and rejected strict
    regressions, so only the marginal band reaches this verdict.
    """

    accept: bool = Field(
        description=(
            "True when the candidate wiki is worth keeping over the baseline despite mixed "
            "improvement metrics (some metrics up, some down, no strict improvement and no "
            "strict regression). False when the baseline should be kept and refinement stopped."
        )
    )


class QueryIntentDecision(BaseModel):
    """A decision model's verdict on a user query's intent."""

    intent: QueryIntentVerdict = Field(description="What the user is asking for.")


class FigureRelevanceDecision(BaseModel):
    """A decision model's verdict on what a figure is worth.

    Choices and bools only, never free-form text: the caption is the VLM's
    job, the decision is the classifier's. ``decorative`` skips the caption
    call and the corpus entry; ``marginal`` keeps the caption but refuses the
    entry. Neither is ever published as a caption.
    """

    verdict: FigureRelevanceVerdict = Field(description="What the figure is worth to the corpus: informative, marginal or decorative.")


class CandidateVerdict(BaseModel):
    """Whether one candidate chunk carries material that answers the query.

    A single boolean field is the widest verdict the decision grammar can
    carry here. A list of models is refused before any request is sent —
    "Output field 'verdicts' is not supported by this model: a list must be of
    two or more string options" — and a list of string options collapses
    verdicts (3 candidates answered as 1), so the tier asks one candidate at
    a time instead.
    """

    relevant: bool = Field(description="True when the chunk contains material that answers the query.")


class ReferenceListVerdict(BaseModel):
    """Whether a piece of a document is, or contains, a list of bibliographic entries.

    The navigation question for reference extraction. One boolean, like every
    judge verdict: the decision grammar carries a single narrow answer per
    request, and the entries themselves are produced by the extraction agent,
    never by the judge.
    """

    has_list: bool = Field(
        description=(
            "True when the material is, or contains, a list of bibliographic entries "
            "(works cited, references, bibliography) - entries that name other documents "
            "with authors, titles, standards, DOIs or URLs. False for prose, tables of "
            "contents, section text that merely mentions references, and anything else."
        )
    )


class CitationPresenceVerdict(BaseModel):
    """Whether a piece of a document cites other works.

    The second navigation question: material that points at a work (``[2]``,
    ``MooreBrooks2021``, ``(Moore et al. 2021)``) even when the list itself is
    elsewhere. One boolean.
    """

    cites: bool = Field(
        description=(
            "True when the material cites other works - by number, key or author-year "
            "marker, or by naming a standard or publication inline. False for material "
            "that mentions no work beyond itself."
        )
    )


#: Every result type kompend hands to a decision model, with the stable label
#: the doctor reports it under. One registry, one place: a decision grammar
#: that refuses a type makes that type's tier silently degrade to a fallback,
#: so ``kompend doctor`` validates this tuple offline (check
#: ``decision-schema``) instead of finding out from a dead tier.
DECISION_RESULT_TYPES: Final[tuple[tuple[str, type[BaseModel]], ...]] = (
    ("error-triage", ErrorDecision),
    ("concept-merge-verdict", ConceptMergeDecision),
    ("concept-cluster-verdict", ConceptClusterDecision),
    ("refinement-gate-verdict", RefinementGateDecision),
    ("query-intent", QueryIntentDecision),
    ("figure-relevance", FigureRelevanceDecision),
    ("source-search-verdict", CandidateVerdict),
    ("reference-list-verdict", ReferenceListVerdict),
    ("citation-presence-verdict", CitationPresenceVerdict),
)


def decision_model_string(config: DecisionConfig | None) -> str | None:
    """Return the configured ``provider/model`` string, if a decision model is enabled.

    The string is used verbatim: provider selection, credentials and base URL
    are the same ones every other model uses, so a decision model needs no
    separate provider configuration.

    ``None`` means "no decision model": the caller keeps its deterministic
    fallback instead of asking for a judgement call.
    """
    return None if config is None else config.resolved_model()
