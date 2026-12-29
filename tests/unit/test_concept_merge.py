"""Tests for the concept-merge guard and the centroid linkage it replaced.

Regression: a reference wiki roundup (2026-11-06) compiled 413
concept candidates down to 31 pages. One transitive union-find chain
absorbed 98 sources under the canonical name "Appendix III - Prediction
of acoustically recorded narrowband speech", swallowing POLQA, MOS,
PESQ, temporal alignment, ACR, idealization and resampling with it.
Same-domain text sits above the cosine threshold for clearly distinct
concepts (measured with the configured embedder: cos(PESQ, POLQA)=0.886,
cos(temporal alignment, resampling)=0.876), and a transitive closure
chained them into one cluster no matter how far apart the endpoints sat.

Two things are pinned here:
- the grouping is centroid linkage, not transitive closure, so a pair that
  is only indirectly connected never lands in the same cluster;
- a merge that would swallow the pool, or a cluster spanning dozens of
  sources, is refused and logged rather than applied silently.
"""

from __future__ import annotations

import json
import logging
import math
from itertools import permutations
from types import SimpleNamespace
from typing import Any

import pytest

from kompend.compilation.flows import assembly as assembly_module
from kompend.compilation.flows.assembly import (
    ConceptMergeSettings,
    MergeStrategy,
    _cluster_cap,
    _may_merge,
    _plan_merge_groups,
    diagnose_concept_merge,
    merge_concepts_for_budget,
    merge_similar_concepts,
)
from kompend.core.cache.store import CacheStore
from kompend.core.config import BudgetConfig, ConceptMergeProfile, DecisionConfig
from kompend.llm.decision import ConceptMergeOutcome, DecisionState

#: The text each concept is embedded as ("<name>. <definition>").
_VECTORS: dict[str, list[float]] = {}


class _FakeProvider:
    """An embedding provider that returns a vector per text by lookup.

    The vectors are handed in as text → vector, so a test can place two
    concepts at a chosen distance without needing a model.
    """

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def embed(self, text: str) -> list[float]:
        return self._vectors[text]


class TestCentroidLinkage:
    """A pair that is only indirectly connected must not merge."""

    def test_a_chain_does_not_collapse_the_pool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Three concepts in a chain stay three under centroid linkage.

        A is close to B, B is close to C, A is far from C. Transitive
        closure merged all three; centroid linkage keeps A and C apart,
        because C's nearest centroid is B's.
        """
        vectors = {
            "A": [1.0, 0.0],
            "B": [0.9, 0.1],
            "C": [0.8, 0.2],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [
            _concept("A", "s1"),
            _concept("B", "s2"),
            _concept("C", "s3"),
        ]

        # cos(A,B)=0.9939 and cos(B,C)=0.9910 both clear 0.99, so transitive
        # closure would chain all three into one cluster. cos(A,C)=0.9702 does
        # not, and the A+B centroid has moved to [0.95, 0.05] by the time C
        # arrives, leaving cos(C, centroid)=0.9818 — below the threshold.
        merged = merge_similar_concepts(
            concepts,
            "fake/model",
            threshold=0.99,
            string_threshold=0.7,
            jaccard_min_token_len=1,
        )

        assert len(merged) == 2, "the chain must not collapse into one concept"
        names = {c["name"] for c in merged}
        assert "A" in names
        assert "C" in names

    def test_a_genuinely_close_pair_still_merges(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two concepts above the threshold are merged, longest name wins."""
        vectors = {
            "Perceptual Evaluation of Speech Quality": [1.0, 0.0],
            "PESQ": [0.99, 0.01],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [
            _concept("PESQ", "s1"),
            _concept("Perceptual Evaluation of Speech Quality", "s2"),
        ]

        merged = merge_similar_concepts(
            concepts,
            "fake/model",
            threshold=0.9,
            string_threshold=0.7,
            jaccard_min_token_len=1,
        )

        assert len(merged) == 1
        assert merged[0]["name"] == "Perceptual Evaluation of Speech Quality"
        assert sorted(merged[0]["sources"]) == ["s1", "s2"]


class TestOrderIndependence:
    """The merge is a function of the pool, not of the extraction order.

    Centroid linkage seeds clusters in input order; without a canonical sort
    the same pool merged to 663-760 concepts across four orders (and
    99-710 at a loose budget) - measured offline, 2026-12-12.
    """

    def test_every_permutation_merges_identically(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The A-B-C chain groups the same way from any starting order.

        Without the sort, C first seeds a cluster that B joins and A does
        not, producing a different merge than A first.
        """
        vectors = {
            "A": [1.0, 0.0],
            "B": [0.9, 0.1],
            "C": [0.8, 0.2],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        base = [_concept("A", "s1"), _concept("B", "s2"), _concept("C", "s3")]

        def outcome(order: list[dict[str, Any]]) -> list[tuple[str, tuple[str, ...]]]:
            merged = merge_similar_concepts(
                [dict(c) for c in order],
                "fake/model",
                threshold=0.99,
                string_threshold=0.7,
                jaccard_min_token_len=1,
            )
            return [(c["name"], tuple(sorted(c["sources"]))) for c in merged]

        expected = outcome(base)
        for order in permutations(base):
            assert outcome(list(order)) == expected

    def test_the_string_fallback_is_order_independent_too(self) -> None:
        concepts = [
            _concept("Listening Effort", "s1"),
            _concept("Listening Efforts", "s2"),
            _concept("Packet Loss", "s1"),
            _concept("Packet Losses", "s2"),
        ]

        def outcome(order: list[dict[str, Any]]) -> list[tuple[str, tuple[str, ...]]]:
            merged = merge_similar_concepts(
                [dict(c) for c in order],
                "hash",
                threshold=0.82,
                string_threshold=0.7,
                jaccard_min_token_len=1,
            )
            return sorted((c["name"], tuple(sorted(c["sources"]))) for c in merged)

        expected = outcome(concepts)
        for order in permutations(concepts):
            assert outcome(list(order)) == expected


class TestDominantClusterWarning:
    """A cluster holding most of the pool means the threshold is mis-calibrated."""

    def test_a_dominant_cluster_warns(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        vectors = {f"C{i}": [1.0, 0.0] for i in range(10)}
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(f"C{i}", f"s{i}") for i in range(10)]

        with caplog.at_level(logging.WARNING, logger="kompend.compilation.flows.assembly"):
            merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.7,
                jaccard_min_token_len=1,
            )

        assert "largest cluster holds 10 of 10 concepts (100%)" in caplog.text
        assert "concept_merge_threshold" in caplog.text
        assert "skipping embedding merge" in caplog.text

    def test_balanced_clusters_stay_quiet(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        vectors = {
            "A": [1.0, 0.0],
            "B": [0.99, 0.01],
            "C": [0.0, 1.0],
            "D": [0.01, 0.99],
            "E": [0.0, -1.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s{i}") for i, name in enumerate(("A", "B", "C", "D", "E"))]

        with caplog.at_level(logging.WARNING, logger="kompend.compilation.flows.assembly"):
            merged = merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.7,
                jaccard_min_token_len=1,
            )

        assert merged
        assert "largest cluster holds" not in caplog.text


class TestLocalGuardDefaults:
    """The direct merge API keeps the local guards off by default."""

    def test_a_dominant_cluster_skips_embedding_merge_instead_of_partial_top_k(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """Ten concepts in one embedding cluster: skip the embedding merge.

        The dominant cluster is detected before merging, the embedding merge
        is skipped and the deterministic string/alias merge runs instead:
        with distinct names nothing collapses.
        """
        vectors = {f"C{i}": [1.0, 0.0] for i in range(10)}
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(f"C{i}", f"s{i}") for i in range(10)]

        with caplog.at_level(logging.WARNING):
            merged = merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.7,
                jaccard_min_token_len=1,
            )

        assert len(merged) == 10, "a dominant embedding cluster must not collapse by top-k"
        assert all(len(concept["sources"]) == 1 for concept in merged)
        assert any("skipping embedding merge" in record.message for record in caplog.records)

    def test_a_local_cap_disabled_by_default_merges_the_pair(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """One pair merges when the local caps are at their disabled defaults."""
        vectors = {
            "A": [1.0, 0.0],
            "B": [0.99, 0.01],
            "C": [0.0, 1.0],
            "D": [-0.99, 0.01],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [
            _concept("A", "s1"),
            _concept("B", "s2"),
            _concept("C", "s3"),
            _concept("D", "s4"),
        ]

        merged = merge_similar_concepts(
            concepts,
            "fake/model",
            threshold=0.9,
            string_threshold=0.7,
            jaccard_min_token_len=1,
        )

        # A and B merge; C and D do not.
        assert len(merged) == 3
        merged_names = {c["name"] for c in merged}
        assert "C" in merged_names
        assert "D" in merged_names
        assert any(len(c["sources"]) == 2 for c in merged)

    def test_local_caps_are_off_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without local caps the merge applies — the direct defaults are permissive."""
        vectors = {f"C{i}": [1.0, 0.0] for i in range(5)}
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(f"C{i}", f"s{i}") for i in range(5)]

        merged = merge_similar_concepts(concepts, "fake/model", threshold=0.9, string_threshold=0.7, jaccard_min_token_len=1)

        assert len(merged) == 1


class TestSourceGuard:
    """A cluster spanning dozens of sources is refused."""

    def test_a_cluster_holding_too_many_sources_is_refused(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """Four sources merged into one, with a cap of two, is refused.

        The refusal is of the wholesale merge: the cluster is merged
        pairwise instead, and every merged concept stays within the cap of
        two sources.
        """
        vectors = {
            "A": [1.0, 0.0],
            "B": [0.99, 0.01],
            "C": [0.98, 0.02],
            "D": [0.97, 0.03],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [
            _concept("A", "s1"),
            _concept("B", "s2"),
            _concept("C", "s3"),
            _concept("D", "s4"),
        ]

        with caplog.at_level(logging.WARNING):
            merged = merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.7,
                jaccard_min_token_len=1,
                max_sources=2,
                similarity_margin=0.95,
            )

        assert len(merged) == 2, "the four concepts must not collapse into one"
        assert all(len(concept["sources"]) <= 2 for concept in merged)
        assert any("refused" in record.message for record in caplog.records)


class TestRefusalLogging:
    """A limited merge logs the shape of the redundancy, not only the verdict."""

    def test_a_refusal_logs_the_cluster_size_distribution(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """The summary names the largest clusters and the sources they hold.

        The verdict alone ("9 concepts / 9 sources") says nothing about what
        the merge wanted to do; the distribution shows the next run the shape
        of the redundancy around it.
        """
        vectors = {
            "A0": [1.0, 0.0],
            "A1": [0.99, 0.01],
            "A2": [0.98, 0.02],
            "A3": [0.97, 0.03],
            "B0": [0.0, 1.0],
            "B1": [0.01, 0.99],
            "B2": [0.02, 0.98],
            "C0": [-1.0, 0.0],
            "C1": [-0.99, 0.01],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s{index}") for index, name in enumerate(vectors)]

        with caplog.at_level(logging.WARNING):
            merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.7,
                jaccard_min_token_len=1,
                max_sources=1,
            )

        summaries = [record.message for record in caplog.records if "Concept merge guard limited the merge" in record.message]
        assert summaries, "the guard must log the limited merge"
        assert any("4 concepts/4 sources" in message and "3 concepts/3 sources" in message for message in summaries), (
            f"the summary must carry the cluster-size distribution: {summaries}"
        )
        assert any("pool 9 concepts in 3 clusters" in message for message in summaries)

    def test_refusals_summarize_once_per_pass(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """N refused clusters produce ONE warning - the histogram appears once."""
        vectors = {
            "A0": [1.0, 0.0],
            "A1": [0.99, 0.01],
            "A2": [0.98, 0.02],
            "A3": [0.97, 0.03],
            "B0": [0.0, 1.0],
            "B1": [0.01, 0.99],
            "B2": [0.02, 0.98],
            "C0": [-1.0, 0.0],
            "C1": [-0.99, 0.01],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s{index}") for index, name in enumerate(vectors)]

        with caplog.at_level(logging.WARNING):
            merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.7,
                jaccard_min_token_len=1,
                max_sources=1,
            )

        summaries = [r.message for r in caplog.records if r.levelno == logging.WARNING and "Concept merge guard limited the merge" in r.message]
        assert len(summaries) == 1, f"one summary per pass: {summaries}"
        assert summaries[0].count("largest:") == 1
        assert "3 refused (9 concepts, 9 sources stay separate)" in summaries[0]

    def test_per_cluster_detail_goes_to_debug(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """The limited clusters keep their per-cluster lines at DEBUG."""
        vectors = {
            "A0": [1.0, 0.0],
            "A1": [0.99, 0.01],
            "A2": [0.98, 0.02],
            "A3": [0.97, 0.03],
            "B0": [0.0, 1.0],
            "B1": [0.01, 0.99],
            "B2": [0.02, 0.98],
            "C0": [-1.0, 0.0],
            "C1": [-0.99, 0.01],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s{index}") for index, name in enumerate(vectors)]

        with caplog.at_level(logging.DEBUG):
            merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.7,
                jaccard_min_token_len=1,
                max_sources=1,
            )

        details = [r.message for r in caplog.records if r.levelno == logging.DEBUG and "Concept merge detail" in r.message]
        assert len(details) == 3, details
        assert all("guard: max_sources" in detail for detail in details)

    def test_the_sweep_path_stays_silent(self, caplog: pytest.LogCaptureFixture) -> None:
        """log=False computes the same plan without a single record; log=True reports one summary."""
        concepts = [_concept(name, f"s{i}") for i, name in enumerate(("A", "B", "C", "D", "E"))]
        groups = {0: [0, 1, 2], 1: [3, 4]}

        with caplog.at_level(logging.DEBUG):
            _plan_merge_groups(concepts, groups, max_sources=1, log=False)
        assert caplog.records == []

        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            _plan_merge_groups(concepts, groups, max_sources=1, log=True)
        summaries = [r.message for r in caplog.records if "Concept merge guard limited the merge" in r.message]
        assert len(summaries) == 1


class TestStringFallback:
    """The offline path keeps working and honours the same guards."""

    def test_the_string_fallback_merges_close_names(self) -> None:
        """With no embedding model the rapidfuzz path merges close names."""
        concepts = [
            _concept("Narrowband speech", "s1"),
            _concept("Narrowband Speechn", "s2"),
            _concept("Perceptual Evaluation", "s3"),
        ]

        merged = merge_similar_concepts(
            concepts,
            "hash",
            threshold=0.82,
            string_threshold=0.7,
            jaccard_min_token_len=1,
        )

        assert len(merged) == 2
        assert any(len(c["sources"]) == 2 for c in merged)

    def test_the_string_fallback_honours_the_guard(self, caplog: pytest.LogCaptureFixture) -> None:
        """The guards apply to the offline path too, not only the embedding one."""
        concepts = [
            _concept("Narrowband speech", "s1"),
            _concept("Narrowband Speechn", "s2"),
        ]

        with caplog.at_level(logging.WARNING):
            merged = merge_similar_concepts(
                concepts,
                "hash",
                threshold=0.82,
                string_threshold=0.7,
                jaccard_min_token_len=1,
                max_sources=1,
            )

        assert len(merged) == 2
        assert any("refused" in record.message for record in caplog.records)


class TestOversizedCluster:
    """A cluster too big for the guards merges its top pairs, not the whole."""

    def test_a_big_cluster_collapses_duplicates_and_keeps_sub_topics(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """The bc35f97e shape: four topics, three revisions each, one cluster.

        The corpus is several revisions of the same documentation, so the
        extraction finds every topic three times and the cluster holds
        twelve of the twenty-four concepts. Merging it whole would exceed
        the source cap, so the cluster takes the pairwise top-K path: the
        top-K merge takes the revisions of each topic, the four topics stay
        four concepts, and the pool shrinks to a corpus-relative count.
        """
        vectors = _revisions_and_fillers()
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"src-{name}") for name in vectors]

        with caplog.at_level(logging.WARNING):
            merged = merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.82,
                string_threshold=0.7,
                jaccard_min_token_len=1,
                max_sources=3,
                similarity_margin=0.95,
            )

        # Twelve concepts became four (one per topic) plus the twelve
        # untouched fillers: the revisions collapsed, nothing else did.
        # max_sources=3 forces the cluster through the pairwise top-k path;
        # the pool of 24 keeps the cluster at exactly 50%, so it is not
        # dominant and the embedding path runs.
        assert len(merged) == 16
        topics = [concept for concept in merged if len(concept["sources"]) > 1]
        assert len(topics) == 4, "each topic must collapse into exactly one concept"
        for topic in topics:
            assert len(topic["sources"]) == 3, "the three revisions of a topic merge"
            assert len({source.split("-", 1)[1].split(" r")[0] for source in topic["sources"]}) == 1, "a merged concept holds one topic only"
        assert any("Concept merge guard limited the merge" in record.message for record in caplog.records)
        assert any("partially merged (8 of 11 pairs)" in record.message for record in caplog.records)


class TestTwoWholeClusters:
    """Two clusters under a local cluster-size cap."""

    def test_a_cluster_over_max_cluster_size_merges_within_the_cap(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        """A cluster over max_cluster_size merges pairwise within the cap.

        Two clusters of four identical concepts each with max_cluster_size=2:
        each cluster's cap is 4 - ceil(4/2) = 2 pairs, so each cluster ends as
        two concepts holding two concepts/sources each, never one whole
        cluster.
        """
        vectors = {
            **{f"one {index}": [1.0, 0.0, 0.0] for index in range(4)},
            **{f"two {index}": [0.0, 1.0, 0.0] for index in range(4)},
            "lone a": [0.0, 0.0, 1.0],
            "lone b": [-1.0, 0.0, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"src-{name}") for name in vectors]

        with caplog.at_level(logging.WARNING):
            merged = merge_similar_concepts(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.7,
                jaccard_min_token_len=1,
                max_cluster_size=2,
            )

        assert len(merged) == 6, "each cluster becomes two concepts plus two singletons"
        assert all(len(concept["sources"]) <= 2 for concept in merged)
        collapsed = [concept for concept in merged if len(concept["sources"]) == 2]
        assert len(collapsed) == 4
        assert not any(len(concept["sources"]) > 2 for concept in merged)
        assert any("Concept merge guard limited the merge" in record.message for record in caplog.records)
        assert any("partially merged (4 of 6 pairs)" in record.message for record in caplog.records)

    def test_two_clusters_both_merge_without_a_key_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A second multi-member cluster is merged, not a lookup failure.

        The merge plan is keyed by the cluster's key in the groups map; a
        plan keyed by anything else raises a KeyError on the second
        cluster, so a corpus where two topics each have duplicates - the
        common case, not just one corpus - crashed the compile.
        """
        vectors = _two_clusters()
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"src-{name}") for name in vectors]

        merged = merge_similar_concepts(
            concepts,
            "fake/model",
            threshold=0.9,
            string_threshold=0.7,
            jaccard_min_token_len=1,
        )

        # Both clusters collapsed: eight concepts became two, and the two
        # singletons stayed as they were.
        assert len(merged) == 4
        collapsed = [concept for concept in merged if len(concept["sources"]) == 4]
        assert len(collapsed) == 2, "each cluster merged into one concept"


class TestNameSignalAndDefinitionBias:
    """A shared domain-template definition must not merge distinct concepts."""

    def test_name_gate_blocks_same_definition_bias(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = {
            "Alpha": [1.0, 0.0, 0.0, 0.0],
            "Beta": [0.0, 1.0, 0.0, 0.0],
            "Alpha. A quality metric in speech assessment": [1.0, 0.0, 0.0, 0.0],
            "Beta. A quality metric in speech assessment": [0.99, 0.05, 0.0, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        shared = "A quality metric in speech assessment"
        concepts = [
            _concept("Alpha", "s1", definition=shared),
            _concept("Beta", "s2", definition=shared),
        ]

        merged = merge_similar_concepts(concepts, "fake/model", threshold=0.8, string_threshold=0.7, jaccard_min_token_len=1)

        assert len(merged) == 2, "similar definitions alone must not merge distinct names"

    def test_weighted_score_keeps_low_name_similarity_apart(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = {
            "Alpha": [1.0, 0.0, 0.0, 0.0],
            "Beta": [0.0, 1.0, 0.0, 0.0],
            "Alpha. d": [1.0, 0.0, 0.0, 0.0],
            "Beta. d": [0.99, 0.05, 0.0, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept("Alpha", "s1", definition="d"), _concept("Beta", "s2", definition="d")]

        # Gate disabled: the weighted score is 0.5 * lexical + 0.5 * 0.99,
        # which stays below 0.8 because the lexical name similarity is low.
        merged = merge_similar_concepts(
            concepts,
            "fake/model",
            threshold=0.8,
            string_threshold=0.7,
            jaccard_min_token_len=1,
            name_min_similarity=0.0,
        )

        assert len(merged) == 2

    def test_close_names_with_matching_definitions_still_merge(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = {
            "Signal Drift": [1.0, 0.0, 0.0],
            "Signal Drifting": [0.99, 0.141, 0.0],
            "Signal Drift. Movement of a clock": [1.0, 0.0, 0.0],
            "Signal Drifting. Movement of a clock": [0.99, 0.141, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [
            _concept("Signal Drift", "s1", definition="Movement of a clock"),
            _concept("Signal Drifting", "s2", definition="Movement of a clock"),
        ]

        merged = merge_similar_concepts(concepts, "fake/model", threshold=0.82, string_threshold=0.7, jaccard_min_token_len=1)

        assert len(merged) == 1


class TestAliasAndTypeRules:
    """Deterministic aliases merge; types and distinct acronyms do not."""

    def test_acronym_and_expansion_merge_with_orthogonal_embeddings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = {
            "PESQ": [1.0, 0.0],
            "Perceptual Evaluation of Speech Quality": [0.0, 1.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept("PESQ", "s1"), _concept("Perceptual Evaluation of Speech Quality", "s2")]

        merged = merge_similar_concepts(concepts, "fake/model", threshold=0.99, string_threshold=0.9, jaccard_min_token_len=1)

        assert len(merged) == 1
        assert merged[0]["name"] == "Perceptual Evaluation of Speech Quality"

    def test_parenthetical_acronym_merges_without_embeddings(self) -> None:
        concepts = [
            _concept("Deep Neural Networks (DNNs)", "s1"),
            _concept("DNN", "s2"),
        ]

        merged = merge_similar_concepts(concepts, "hash", threshold=0.99, string_threshold=0.95, jaccard_min_token_len=1)

        assert len(merged) == 1

    def test_reordered_name_tokens_merge_deterministically(self) -> None:
        concepts = [
            _concept("Speech Quality, Perceptual Evaluation of", "s1"),
            _concept("Perceptual Evaluation of Speech Quality", "s2"),
        ]

        merged = merge_similar_concepts(concepts, "hash", threshold=0.99, string_threshold=0.95, jaccard_min_token_len=1)

        assert len(merged) == 1

    def test_distinct_acronyms_never_merge(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = {
            "PESQ": [1.0, 0.0, 0.0],
            "POLQA": [1.0, 0.0, 0.0],
            "PESQ. d": [1.0, 0.0, 0.0],
            "POLQA. d": [1.0, 0.0, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [
            _concept("PESQ", "s1", definition="d"),
            _concept("POLQA", "s2", definition="d"),
        ]

        merged = merge_similar_concepts(concepts, "fake/model", threshold=0.8, string_threshold=0.7, jaccard_min_token_len=1)

        assert len(merged) == 2

    def test_cross_type_entries_do_not_merge_without_explicit_alias(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = {
            "Speech Quality": [1.0, 0.0, 0.0],
            "Speech Quality Group": [1.0, 0.0, 0.0],
            "Speech Quality. d": [1.0, 0.0, 0.0],
            "Speech Quality Group. d": [1.0, 0.0, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts: list[dict[str, Any]] = [
            _concept("Speech Quality", "s1", definition="d"),
            {"name": "Speech Quality Group", "kind": "entity", "type": "Organization", "sources": ["s2"], "definitions": ["d"]},
        ]

        merged = merge_similar_concepts(concepts, "fake/model", threshold=0.8, string_threshold=0.7, jaccard_min_token_len=1)

        assert len(merged) == 2

    def test_explicit_alias_allows_cross_type_merge(self) -> None:
        concepts: list[dict[str, Any]] = [
            {
                "name": "PESQ",
                "kind": "concept",
                "aliases": ["Perceptual Evaluation of Speech Quality"],
                "sources": ["s1"],
                "definitions": ["d"],
            },
            {
                "name": "Perceptual Evaluation of Speech Quality",
                "kind": "entity",
                "type": "Standard",
                "sources": ["s2"],
                "definitions": ["d"],
            },
        ]

        merged = merge_similar_concepts(concepts, "hash", threshold=0.99, string_threshold=0.95, jaccard_min_token_len=1)

        assert len(merged) == 1
        assert sorted(merged[0]["sources"]) == ["s1", "s2"]

    def test_cross_type_acronym_expansion_is_not_an_explicit_alias(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = {
            "MOS": [1.0, 0.0],
            "Mean Opinion Score": [1.0, 0.0],
            "MOS. d": [1.0, 0.0],
            "Mean Opinion Score. d": [1.0, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [
            _concept("MOS", "s1", definition="d"),
            {"name": "Mean Opinion Score", "kind": "entity", "type": "Standard", "sources": ["s2"], "definitions": ["d"]},
        ]

        merged = merge_similar_concepts(concepts, "fake/model", threshold=0.8, string_threshold=0.7, jaccard_min_token_len=1)

        assert len(merged) == 2


class TestDominantClusterFallback:
    """A majority embedding cluster skips embedding merge for string/alias merge."""

    def test_dominant_cluster_falls_back_and_records_diagnostics(self, monkeypatch: pytest.MonkeyPatch) -> None:
        names = [f"Concept {word}" for word in ("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa")]
        vectors: dict[str, list[float]] = {}
        for name in names:
            vectors[name] = [1.0, 0.0, 0.0]
            vectors[f"{name}. Shared domain definition"] = [1.0, 0.0, 0.0]
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"src-{name}", definition="Shared domain definition") for name in names]

        report = diagnose_concept_merge(
            concepts,
            "fake/model",
            threshold=0.82,
            string_threshold=0.99,
            borderline_band=0.0,
            sweep=[0.82],
        )

        assert report.strategy is MergeStrategy.DOMINANT_FALLBACK
        assert report.fallback_reason == "dominant"
        assert report.dominant is True
        assert report.largest_cluster == 10
        assert report.largest_cluster_share == 1.0
        assert report.removed == 0
        assert report.clusters == ()
        assert report.threshold_sensitivity[0].dominant is True
        assert report.threshold_sensitivity[0].strategy == "dominant_fallback"

    def test_dominant_fallback_still_merges_deterministic_aliases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        names = [f"Topic {word}" for word in ("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta")]
        vectors: dict[str, list[float]] = {}
        for name in names:
            vectors[name] = [1.0, 0.0, 0.0]
        vectors["PESQ"] = [1.0, 0.0, 0.0]
        vectors["Perceptual Evaluation of Speech Quality"] = [1.0, 0.0, 0.0]
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s-{name}") for name in names] + [
            _concept("PESQ", "s-p"),
            _concept("Perceptual Evaluation of Speech Quality", "s-exp"),
        ]

        merged = merge_similar_concepts(
            concepts,
            "fake/model",
            threshold=0.82,
            string_threshold=0.99,
            jaccard_min_token_len=1,
        )

        assert len(merged) == 9
        assert any(concept["name"] == "Perceptual Evaluation of Speech Quality" and len(concept["sources"]) == 2 for concept in merged)


class TestModelProfileCalibration:
    """Per-embedding-model profiles override the scalar budget values."""

    def test_profile_resolves_by_model_string_or_slug(self) -> None:

        budget = BudgetConfig(
            concept_merge_threshold=0.9,
            concept_merge_profiles={
                "embeddinggemma-2:440m": ConceptMergeProfile(
                    threshold=0.6,
                    name_weight=0.7,
                    max_sources=3,
                    max_cluster_size=8,
                    collapse_share=0.7,
                    stability_delta=0.05,
                ),
            },
        )

        matched = ConceptMergeSettings.from_budget(budget, "ollama/embeddinggemma-2:440m")
        assert matched.threshold == 0.6
        assert matched.name_weight == 0.7
        assert matched.max_sources == 3
        assert matched.max_cluster_size == 8
        assert matched.collapse_share == 0.7
        assert matched.stability_delta == 0.05
        assert matched.string_threshold == budget.concept_string_merge_threshold

        fallback = ConceptMergeSettings.from_budget(budget, "ollama/other-model")
        assert fallback.threshold == 0.9
        assert fallback.max_sources == budget.concept_merge_max_sources
        assert fallback.max_cluster_size == budget.concept_merge_max_cluster_size
        assert fallback.collapse_share == budget.concept_merge_collapse_share
        assert fallback.stability_delta == budget.concept_merge_stability_delta

    def test_profile_threshold_changes_the_merge(self, monkeypatch: pytest.MonkeyPatch) -> None:

        vectors = {
            "Alpha": [1.0, 0.0],
            "Beta": [1.0, 0.0],
            "Alpha. def": [1.0, 0.0],
            "Beta. def": [0.3, 0.9539],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept("Alpha", "s1", definition="def"), _concept("Beta", "s2", definition="def")]
        strict = BudgetConfig(concept_merge_threshold=0.9, concept_merge_borderline_band=0.0)
        relaxed = BudgetConfig(
            concept_merge_threshold=0.9,
            concept_merge_borderline_band=0.0,
            # A two-concept pool puts 100% of its potential reduction in one
            # cluster, which the default collapse guard would treat as a
            # collapse; this test isolates the profile's threshold override.
            concept_merge_collapse_share=1.0,
            concept_merge_profiles={"fake/model": ConceptMergeProfile(threshold=0.5)},
        )

        assert len(merge_concepts_for_budget(concepts, "fake/model", strict)) == 2
        assert len(merge_concepts_for_budget(concepts, "fake/model", relaxed)) == 1


class TestDecisionAdjudication:
    """Borderline pairs go to the decision model; verdicts are cached and fail closed."""

    def test_decision_accept_merges_borderline_pair_and_passes_definitions(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(self._borderline_vectors()),
        )
        calls: list[dict[str, Any]] = []

        def _decide(config: Any, **kwargs: Any) -> ConceptMergeOutcome:
            calls.append(kwargs)
            return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=True)

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_merge", _decide)
        merged = merge_similar_concepts(
            self._borderline_concepts(),
            "fake/model",
            threshold=0.91,
            string_threshold=0.7,
            jaccard_min_token_len=1,
            borderline_band=0.05,
            decision=self._decision_config(),
        )

        assert len(merged) == 1
        assert len(calls) == 1
        assert calls[0]["name_a"] == "Alpha Method"
        assert calls[0]["name_b"] == "Alpha Method Extended"
        assert calls[0]["definition_a"] == "First concept"
        assert calls[0]["definition_b"] == "Second concept"

    def test_decision_reject_keeps_pair_separate_and_queues_review(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(self._borderline_vectors()),
        )
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.decide_concept_merge",
            lambda config, **kwargs: ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=False),
        )

        report = diagnose_concept_merge(
            self._borderline_concepts(),
            "fake/model",
            threshold=0.91,
            string_threshold=0.7,
            borderline_band=0.05,
            decision=self._decision_config(),
            sweep=[],
        )

        assert report.removed == 0
        assert len(report.decisions) == 1
        assert report.decisions[0].state == DecisionState.ANSWERED.value
        assert report.decisions[0].accepted is False
        assert len(report.review_queue) == 1

    def test_decision_unavailable_fails_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:

        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(self._borderline_vectors()),
        )
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.decide_concept_merge",
            lambda config, **kwargs: ConceptMergeOutcome(state=DecisionState.UNAVAILABLE),
        )

        report = diagnose_concept_merge(
            self._borderline_concepts(),
            "fake/model",
            threshold=0.91,
            string_threshold=0.7,
            borderline_band=0.05,
            decision=self._decision_config(),
            sweep=[],
        )

        assert report.removed == 0
        assert report.decisions[0].state == DecisionState.UNAVAILABLE.value
        assert report.decisions[0].accepted is False
        assert len(report.review_queue) == 1

    def test_decision_verdict_is_cached_by_pair_and_model(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:

        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(self._borderline_vectors()),
        )
        calls = 0

        def _decide(config: Any, **kwargs: Any) -> ConceptMergeOutcome:
            nonlocal calls
            calls += 1
            return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=True)

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_merge", _decide)
        cache = CacheStore(tmp_path)
        decision_config = self._decision_config()

        first = diagnose_concept_merge(
            self._borderline_concepts(),
            "fake/model",
            threshold=0.91,
            string_threshold=0.7,
            borderline_band=0.05,
            decision=decision_config,
            cache=cache,
            sweep=[],
        )
        second = diagnose_concept_merge(
            self._borderline_concepts(),
            "fake/model",
            threshold=0.91,
            string_threshold=0.7,
            borderline_band=0.05,
            decision=decision_config,
            cache=cache,
            sweep=[],
        )

        assert calls == 1
        assert first.decisions[0].cached is False
        assert second.decisions[0].cached is True
        assert second.decisions[0].accepted is True
        assert first.removed == second.removed == 1

    def test_no_decision_call_for_obvious_match_or_non_match(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vectors = {
            "Gamma Signal": [1.0, 0.0, 0.0],
            "Gamma Signal Two": [0.99, 0.141, 0.0],
            "Delta Noise": [0.0, 1.0, 0.0],
            "Gamma Signal. d": [1.0, 0.0, 0.0],
            "Gamma Signal Two. d": [0.99, 0.141, 0.0],
            "Delta Noise. d": [0.0, 1.0, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )

        def _fail(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("the decision model must not be called for obvious pairs")

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_merge", _fail)
        concepts = [
            _concept("Gamma Signal", "s1", definition="d"),
            _concept("Gamma Signal Two", "s2", definition="d"),
            _concept("Delta Noise", "s3", definition="d"),
        ]

        merged = merge_similar_concepts(
            concepts,
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            jaccard_min_token_len=1,
            borderline_band=0.05,
            decision=self._decision_config(),
        )

        assert len(merged) == 2

    def test_decision_attempts_are_bounded_to_top_pairs(self, monkeypatch: pytest.MonkeyPatch) -> None:

        vectors = {
            "Alpha One": [1.0, 0.0, 0.0],
            "Alpha Two": [1.0, 0.0, 0.0],
            "Beta Three": [1.0, 0.0, 0.0],
            "Alpha One. d": [1.0, 0.0, 0.0],
            "Alpha Two. d": [0.78, 0.626, 0.0],
            "Beta Three. d": [0.78, 0.0, 0.626],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        calls: list[dict[str, Any]] = []

        def _decide(config: Any, **kwargs: Any) -> ConceptMergeOutcome:
            calls.append(kwargs)
            return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=True)

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_merge", _decide)
        concepts = [
            _concept("Alpha One", "s1", definition="d"),
            _concept("Alpha Two", "s2", definition="d"),
            _concept("Beta Three", "s3", definition="d"),
        ]

        report = diagnose_concept_merge(
            concepts,
            "fake/model",
            threshold=0.91,
            string_threshold=0.7,
            borderline_band=0.05,
            decision_max_pairs=1,
            decision=self._decision_config(),
            sweep=[],
        )

        assert len(calls) == 1
        assert len(report.decisions) == 1
        assert report.decisions[0].accepted is True
        assert report.removed == 1

    @staticmethod
    def _borderline_concepts() -> list[dict[str, Any]]:
        return [
            _concept("Alpha Method", "s1", definition="First concept"),
            _concept("Alpha Method Extended", "s2", definition="Second concept"),
        ]

    @staticmethod
    def _borderline_vectors() -> dict[str, list[float]]:
        return {
            "Alpha Method": [1.0, 0.0, 0.0],
            "Alpha Method Extended": [0.99, 0.141, 0.0],
            "Alpha Method. First concept": [1.0, 0.0, 0.0],
            "Alpha Method Extended. Second concept": [0.78, 0.626, 0.0],
        }

    @staticmethod
    def _decision_config() -> Any:

        return DecisionConfig(enabled=True, model="typesafe/jev-latest")


class TestConceptClusterReview:
    """Large clusters are judged by the decision model before they merge (A1)."""

    def test_prompt_identity_includes_the_typed_question(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The schema description is the decision model's question; reword it and cached verdicts miss."""
        before = assembly_module.concept_cluster_prompt_identity()
        fake = SimpleNamespace(model_fields={"one_page": SimpleNamespace(description="a different question")})
        monkeypatch.setattr(assembly_module, "ConceptClusterDecision", fake)
        assert assembly_module.concept_cluster_prompt_identity() != before

    def test_review_accepts_clusters_and_records_verdicts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_vectors(monkeypatch)
        calls: list[dict[str, Any]] = []

        def _decide_cluster(config: Any, **kwargs: Any) -> ConceptMergeOutcome:
            calls.append(kwargs)
            return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=True)

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_cluster", _decide_cluster)
        report = diagnose_concept_merge(
            self._cluster_concepts(),
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            review_clusters=True,
            review_min_size=4,
            decision=self._decision_config(),
            sweep=[],
        )

        assert len(calls) == 2, "both four-member clusters are judged"
        assert all(len(call["entries"]) == 4 for call in calls)
        assert all(call["entries"][0].definition == "d" for call in calls), "the full definition reaches the judge, never cropped"
        assert report.strategy is MergeStrategy.EMBEDDING
        assert report.fallback_reason == ""
        assert len(report.cluster_decisions) == 2
        assert all(record.accepted and record.state == DecisionState.ANSWERED.value and record.size == 4 for record in report.cluster_decisions)
        assert report.removed == 6, "eight concepts collapse to two"

    def test_review_reject_keeps_the_cluster_separate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_vectors(monkeypatch)
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.decide_concept_cluster",
            lambda config, **kwargs: ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=False),
        )
        report = diagnose_concept_merge(
            self._cluster_concepts(),
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            review_clusters=True,
            review_min_size=4,
            decision=self._decision_config(),
            sweep=[],
        )

        assert report.removed == 0, "a rejected cluster keeps its members separate"
        assert all(not record.accepted for record in report.cluster_decisions)
        refused = [cluster for cluster in report.clusters if cluster.outcome == "refused"]
        assert len(refused) == 2
        assert all(cluster.guard == "decision_model" for cluster in refused)

    def test_opt_out_never_calls_the_decision_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_vectors(monkeypatch)

        def _fail(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("review_clusters=False must never judge clusters")

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_cluster", _fail)
        merged = merge_similar_concepts(
            self._cluster_concepts(),
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            jaccard_min_token_len=1,
            review_clusters=False,
            decision=self._decision_config(),
        )
        assert len(merged) == 2

    def test_unresolved_decision_model_skips_the_review(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_vectors(monkeypatch)

        def _fail(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("without a resolved decision model the review must not run")

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_cluster", _fail)
        for decision in (None, DecisionConfig(enabled=False)):
            merged = merge_similar_concepts(
                self._cluster_concepts(),
                "fake/model",
                threshold=0.82,
                string_threshold=0.7,
                jaccard_min_token_len=1,
                review_clusters=True,
                decision=decision,
            )
            assert len(merged) == 2

    def test_clusters_below_the_min_size_are_not_judged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_vectors(monkeypatch)
        calls: list[dict[str, Any]] = []

        def _decide_cluster(config: Any, **kwargs: Any) -> ConceptMergeOutcome:
            calls.append(kwargs)
            return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=True)

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_cluster", _decide_cluster)
        report = diagnose_concept_merge(
            self._cluster_concepts(),
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            review_clusters=True,
            review_min_size=5,
            decision=self._decision_config(),
            sweep=[],
        )

        assert calls == []
        assert report.cluster_decisions == ()
        assert report.removed == 6

    def test_max_clusters_caps_and_orders_by_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        groups = (("alpha", 5), ("beta", 4), ("gamma", 4))
        self._patch_vectors(monkeypatch, groups)
        calls: list[dict[str, Any]] = []

        def _decide_cluster(config: Any, **kwargs: Any) -> ConceptMergeOutcome:
            calls.append(kwargs)
            return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=True)

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_cluster", _decide_cluster)
        report = diagnose_concept_merge(
            self._cluster_concepts(groups),
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            review_clusters=True,
            review_min_size=4,
            review_max_clusters=2,
            decision=self._decision_config(),
            sweep=[],
        )

        assert len(calls) == 2, "the cap bounds the judge calls"
        assert [record.size for record in report.cluster_decisions] == [5, 4], "largest first"
        assert any("alpha r0" in record.names for record in report.cluster_decisions), "the largest cluster is judged"
        assert not any("gamma r0" in record.names for record in report.cluster_decisions), "the tie goes to the lower leader key"

    def test_accepted_cluster_still_honours_local_caps(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_vectors(monkeypatch)
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.decide_concept_cluster",
            lambda config, **kwargs: ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=True),
        )
        report = diagnose_concept_merge(
            self._cluster_concepts(),
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            review_clusters=True,
            review_min_size=4,
            max_sources=2,
            decision=self._decision_config(),
            sweep=[],
        )

        assert report.strategy is MergeStrategy.EMBEDDING
        assert all(record.accepted for record in report.cluster_decisions)
        for cluster in report.clusters:
            assert cluster.outcome == "partial"
            assert cluster.guard == "max_sources"
            assert all(len(group) <= 2 for group in cluster.merged_groups)

    def test_unavailable_fails_closed_with_one_warning(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        self._patch_vectors(monkeypatch)
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.decide_concept_cluster",
            lambda config, **kwargs: ConceptMergeOutcome(state=DecisionState.UNAVAILABLE),
        )
        with caplog.at_level(logging.WARNING, logger="kompend.compilation.flows.assembly"):
            report = diagnose_concept_merge(
                self._cluster_concepts(),
                "fake/model",
                threshold=0.82,
                string_threshold=0.7,
                review_clusters=True,
                review_min_size=4,
                decision=self._decision_config(),
                sweep=[],
            )

        assert report.removed == 0, "an unavailable verdict keeps the members separate"
        assert all(record.state == DecisionState.UNAVAILABLE.value and not record.accepted for record in report.cluster_decisions)
        warnings = [record.message for record in caplog.records if "decision model unavailable" in record.message]
        assert len(warnings) == 1, f"one aggregated warning per pass: {warnings}"
        assert "2 cluster(s)" in warnings[0]

    def test_cluster_verdicts_are_cached(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
        self._patch_vectors(monkeypatch)
        calls = 0

        def _decide_cluster(config: Any, **kwargs: Any) -> ConceptMergeOutcome:
            nonlocal calls
            calls += 1
            return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=False)

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_cluster", _decide_cluster)
        cache = CacheStore(tmp_path)
        options: dict[str, Any] = {
            "threshold": 0.82,
            "string_threshold": 0.7,
            "review_clusters": True,
            "review_min_size": 4,
            "decision": self._decision_config(),
            "sweep": [],
        }

        first = diagnose_concept_merge(self._cluster_concepts(), "fake/model", cache=cache, **options)
        second = diagnose_concept_merge(self._cluster_concepts(), "fake/model", cache=cache, **options)

        assert calls == 2, "only the first run asks the model"
        assert first.cluster_decisions
        assert all(not record.cached for record in first.cluster_decisions)
        assert second.cluster_decisions
        assert all(record.cached for record in second.cluster_decisions)
        assert first.removed == second.removed == 0

    def test_budget_path_reviews_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._patch_vectors(monkeypatch)
        calls: list[dict[str, Any]] = []

        def _decide_cluster(config: Any, **kwargs: Any) -> ConceptMergeOutcome:
            calls.append(kwargs)
            return ConceptMergeOutcome(state=DecisionState.ANSWERED, same_concept=True)

        monkeypatch.setattr("kompend.compilation.flows.assembly.decide_concept_cluster", _decide_cluster)
        budget = BudgetConfig(concept_merge_threshold=0.82, concept_merge_borderline_band=0.0, concept_merge_collapse_share=1.0)
        merged = merge_concepts_for_budget(self._cluster_concepts(), "fake/model", budget, decision=self._decision_config())
        assert len(calls) == 2, "the budget default reviews clusters"
        assert len(merged) == 2

    def test_budget_and_profile_resolve_the_review_settings(self) -> None:
        budget = BudgetConfig(
            concept_merge_review_clusters=False,
            concept_merge_review_min_size=6,
            concept_merge_review_max_clusters=3,
            concept_merge_profiles={"fake/model": ConceptMergeProfile(review_min_size=2, review_max_clusters=8)},
        )
        matched = ConceptMergeSettings.from_budget(budget, "fake/model")
        assert matched.review_clusters is False
        assert matched.review_min_size == 2, "the profile overrides the budget"
        assert matched.review_max_clusters == 8
        fallback = ConceptMergeSettings.from_budget(budget, "other/model")
        assert fallback.review_min_size == 6
        assert fallback.review_max_clusters == 3

    @staticmethod
    def _patch_vectors(monkeypatch: pytest.MonkeyPatch, groups: tuple[tuple[str, int], ...] = (("alpha", 4), ("beta", 4))) -> None:
        bases = {"alpha": [1.0, 0.0, 0.0], "beta": [0.0, 1.0, 0.0], "gamma": [0.0, 0.0, 1.0]}
        vectors: dict[str, list[float]] = {}
        for group, count in groups:
            for revision in range(count):
                name = f"{group} r{revision}"
                vectors[name] = bases[group]
                vectors[f"{name}. d"] = bases[group]
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )

    @staticmethod
    def _cluster_concepts(groups: tuple[tuple[str, int], ...] = (("alpha", 4), ("beta", 4))) -> list[dict[str, Any]]:
        return [_concept(f"{group} r{revision}", f"s-{group}{revision}", definition="d") for group, count in groups for revision in range(count)]

    @staticmethod
    def _decision_config() -> Any:

        return DecisionConfig(enabled=True, model="typesafe/jev-latest")


class TestDiagnosticsReport:
    """Dry-run report carries the full calibration picture and is deterministic."""

    def test_report_contains_distribution_pairs_clusters_and_sweep(self, monkeypatch: pytest.MonkeyPatch) -> None:

        vectors = {
            "Alpha One": [1.0, 0.0, 0.0],
            "Alpha Two": [0.99, 0.141, 0.0],
            "Beta One": [0.0, 1.0, 0.0],
            "Beta Two": [0.01, 0.9999, 0.0],
            "Alpha One. d": [1.0, 0.0, 0.0],
            "Alpha Two. d": [0.99, 0.141, 0.0],
            "Beta One. d": [0.0, 1.0, 0.0],
            "Beta Two. d": [0.01, 0.9999, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s-{name}", definition="d") for name in ("Alpha One", "Alpha Two", "Beta One", "Beta Two")]
        snapshot = [dict(concept) for concept in concepts]

        report = diagnose_concept_merge(
            concepts,
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            sweep=[0.5, 0.82, 0.99],
        )

        assert concepts == snapshot, "diagnostics must not mutate the pool"
        assert report.pool_size == 4
        assert report.strategy is MergeStrategy.EMBEDDING
        assert report.nearest_neighbor.count == 4
        assert report.nearest_neighbor.median is not None
        assert report.candidate_pairs
        assert any(pair.above_threshold for pair in report.candidate_pairs)
        assert report.clusters
        assert all(cluster.outcome in {"merged_whole", "merged_pairwise", "partial", "refused"} for cluster in report.clusters)
        assert [entry.threshold for entry in report.threshold_sensitivity] == [0.5, 0.82, 0.99]
        removed_by_threshold = {entry.threshold: entry.removed for entry in report.threshold_sensitivity}
        assert removed_by_threshold[0.5] >= removed_by_threshold[0.99]
        assert json.loads(report.to_json())["pool_size"] == 4

    def test_report_shows_guard_and_top_k_outcome(self, monkeypatch: pytest.MonkeyPatch) -> None:

        vectors = _revisions_and_fillers()
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"src-{name}") for name in vectors]

        report = diagnose_concept_merge(
            concepts,
            "fake/model",
            threshold=0.82,
            string_threshold=0.7,
            max_sources=3,
            similarity_margin=0.95,
            sweep=[0.82],
        )

        topic_cluster = next(cluster for cluster in report.clusters if cluster.size == 12)
        assert topic_cluster.guard == "max_sources"
        assert topic_cluster.outcome == "partial"
        assert topic_cluster.merged_pairs == 8
        assert len(topic_cluster.merged_groups) == 4
        assert all(len(group) == 3 for group in topic_cluster.merged_groups)
        assert report.removed == 8

    def test_report_is_deterministic_across_input_orders(self, monkeypatch: pytest.MonkeyPatch) -> None:

        vectors = {
            "Alpha One": [1.0, 0.0, 0.0],
            "Alpha Two": [0.99, 0.141, 0.0],
            "Beta One": [0.0, 1.0, 0.0],
            "Beta Two": [0.01, 0.9999, 0.0],
            "Alpha One. d": [1.0, 0.0, 0.0],
            "Alpha Two. d": [0.99, 0.141, 0.0],
            "Beta One. d": [0.0, 1.0, 0.0],
            "Beta Two. d": [0.01, 0.9999, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s-{name}", definition="d") for name in ("Alpha One", "Alpha Two", "Beta One", "Beta Two")]

        def _report(order: list[dict[str, Any]]) -> dict[str, Any]:
            return diagnose_concept_merge(
                [dict(concept) for concept in order],
                "fake/model",
                threshold=0.82,
                string_threshold=0.7,
                sweep=[0.5, 0.82, 0.99],
            ).to_dict()

        expected = _report(concepts)
        for order in permutations(concepts):
            assert _report(list(order)) == expected


class TestLocalCapMath:
    """The cluster cap and pair admissibility follow the local caps only."""

    def test_cluster_cap_takes_the_smaller_enabled_local_cap(self) -> None:
        concepts = [_concept(f"C{i}", f"s{i}") for i in range(12)]
        members = list(range(12))

        # 12 sources at max_sources=3 => 12 - ceil(12/3) = 8.
        assert _cluster_cap(members, concepts, max_sources=3, max_cluster_size=0) == 8
        # 12 members at max_cluster_size=4 => 12 - ceil(12/4) = 9.
        assert _cluster_cap(members, concepts, max_sources=0, max_cluster_size=4) == 9
        assert _cluster_cap(members, concepts, max_sources=3, max_cluster_size=4) == 8
        # Both caps disabled: the cluster may collapse to one concept.
        assert _cluster_cap(members, concepts, max_sources=0, max_cluster_size=0) == 11

    def test_may_merge_enforces_both_caps(self) -> None:
        concepts = [_concept("A", "s1"), _concept("B", "s2"), _concept("C", "s1")]

        assert _may_merge(concepts, [0], [1], max_sources=1, max_cluster_size=0) is False
        assert _may_merge(concepts, [0], [2], max_sources=1, max_cluster_size=0) is True
        assert _may_merge(concepts, [0, 2], [1], max_sources=0, max_cluster_size=2) is False
        assert _may_merge(concepts, [0, 2], [1], max_sources=3, max_cluster_size=3) is True

    def test_max_cluster_size_triggers_pairwise_merge_with_its_guard(self) -> None:
        concepts = [_concept(f"c{i}", f"s{i}") for i in range(4)]

        result, outcomes = _plan_merge_groups(
            concepts,
            {0: [0, 1, 2, 3]},
            max_cluster_size=2,
            pair_similarity=lambda _left, _right: 1.0,
            log=False,
        )

        assert len(result) == 2
        assert all(len(concept["sources"]) == 2 for concept in result)
        assert len(outcomes) == 1
        assert outcomes[0].guard == "max_cluster_size"
        assert outcomes[0].outcome == "partial"
        assert outcomes[0].merged_pairs == 2
        assert outcomes[0].total_pairs == 3

    def test_a_cluster_within_max_cluster_size_merges_whole(self) -> None:
        concepts = [_concept(f"c{i}", f"s{i}") for i in range(3)]

        result, outcomes = _plan_merge_groups(concepts, {0: [0, 1, 2]}, max_cluster_size=3, log=False)

        assert len(result) == 1
        assert outcomes[0].outcome == "merged_whole"
        assert outcomes[0].guard == ""


class TestVetoedClusters:
    """A vetoed cluster keeps its members separate with the decision-model guard."""

    def test_vetoed_cluster_stays_separate_with_decision_model_guard(self, caplog: pytest.LogCaptureFixture) -> None:
        concepts = [_concept(f"c{i}", f"s{i}") for i in range(3)]

        with caplog.at_level(logging.WARNING):
            result, outcomes = _plan_merge_groups(concepts, {0: [0, 1, 2]}, vetoed=[0], log=True)

        assert len(result) == 3
        assert outcomes[0].outcome == "refused"
        assert outcomes[0].guard == "decision_model"
        assert outcomes[0].merged_pairs == 0
        assert outcomes[0].merged_groups == ()
        assert any("1 refused" in record.message for record in caplog.records)

    def test_unvetoed_cluster_still_merges_whole(self) -> None:
        concepts = [_concept(f"c{i}", f"s{i}") for i in range(5)]

        result, outcomes = _plan_merge_groups(concepts, {0: [0, 1, 2], 1: [3, 4]}, vetoed=[1], log=False)

        assert len(result) == 3
        assert outcomes[0].outcome == "merged_whole"
        assert outcomes[1].outcome == "refused"
        assert outcomes[1].guard == "decision_model"


class TestCollapseShareGuard:
    """A clustering dominated by its largest clusters falls back to string merge."""

    def test_largest_clusters_over_share_fall_back_to_string_merge(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        vectors = {
            **{name: [1.0, 0.0, 0.0] for name in ("Alpha One", "Alpha Two", "Alpha Three", "Alpha Four")},
            **{name: [0.0, 1.0, 0.0] for name in ("Beta One", "Beta Two", "Beta Three")},
            "Gamma": [0.0, 0.0, 1.0],
            "Delta": [-1.0, 0.0, 0.0],
        }
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s-{name}") for name in vectors]

        with caplog.at_level(logging.WARNING):
            report = diagnose_concept_merge(
                concepts,
                "fake/model",
                threshold=0.9,
                string_threshold=0.99,
                borderline_band=0.0,
                stability_delta=0.0,
                collapse_share=0.5,
                sweep=[0.9],
            )

        assert report.strategy is MergeStrategy.GUARD_FALLBACK
        assert report.fallback_reason == "collapse_share"
        assert report.removed == 0
        assert "three largest clusters hold 5 of 5 potential reductions (100% > 50%)" in caplog.text
        assert [entry.threshold for entry in report.threshold_sensitivity] == [0.9]

    def test_spread_clusters_pass_the_collapse_share_guard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        words = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa")
        vectors: dict[str, list[float]] = {}
        for index, word in enumerate(words):
            basis = [0.0] * len(words)
            basis[index] = 1.0
            for side in ("One", "Two"):
                vectors[f"Topic {word} {side}"] = basis
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s-{name}") for name in vectors]

        report = diagnose_concept_merge(
            concepts,
            "fake/model",
            threshold=0.9,
            string_threshold=0.99,
            borderline_band=0.0,
            stability_delta=0.0,
            collapse_share=0.5,
            sweep=[0.9],
        )

        assert report.strategy is MergeStrategy.EMBEDDING
        assert report.fallback_reason == ""
        assert report.removed == 10


class TestStabilityGuard:
    """A threshold sitting on a clustering cliff falls back to string merge."""

    def test_a_threshold_on_a_cliff_falls_back_to_string_merge(self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING):
            report = self._report(monkeypatch, self._vectors(cliff=True), delta=0.05)

        assert report.strategy is MergeStrategy.GUARD_FALLBACK
        assert report.fallback_reason == "stability"
        assert report.removed == 0
        assert "stability cliff" in caplog.text
        assert [entry.threshold for entry in report.threshold_sensitivity] == [0.8]

    def test_a_flat_threshold_passes_the_stability_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        report = self._report(monkeypatch, self._vectors(cliff=False), delta=0.05)

        assert report.strategy is MergeStrategy.EMBEDDING
        assert report.fallback_reason == ""
        assert report.removed == 1

    def test_zero_delta_disables_the_stability_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        report = self._report(monkeypatch, self._vectors(cliff=True), delta=0.0)

        assert report.strategy is MergeStrategy.EMBEDDING
        assert report.fallback_reason == ""
        assert report.removed == 1

    def _vectors(self, *, cliff: bool) -> dict[str, list[float]]:
        beta = [0.82, math.sqrt(1.0 - 0.82**2), 0.0] if cliff else [1.0, 0.0, 0.0]
        return {
            "Alpha": [1.0, 0.0, 0.0],
            "Beta": beta,
            "Gamma": [0.0, 0.0, 1.0],
            "Delta": [-1.0, 0.0, 0.0],
        }

    def _report(self, monkeypatch: pytest.MonkeyPatch, vectors: dict[str, list[float]], *, delta: float) -> Any:
        monkeypatch.setattr(
            "kompend.compilation.flows.assembly.make_provider",
            lambda _model: _FakeProvider(vectors),
        )
        concepts = [_concept(name, f"s-{name}") for name in vectors]
        return diagnose_concept_merge(
            concepts,
            "fake/model",
            threshold=0.8,
            string_threshold=0.99,
            name_weight=0.0,
            name_min_similarity=0.0,
            borderline_band=0.0,
            collapse_share=1.0,
            stability_delta=delta,
            sweep=[0.8],
        )


def _two_clusters() -> dict[str, list[float]]:
    """Two clusters of four near-duplicate concepts each, plus two singletons.

    The clusters sit apart (their members are near-copies within a cluster
    and far from the other cluster), so both land as multi-member groups.
    The two singletons give the pool the size the budget is derived from.
    """
    vectors: dict[str, list[float]] = {}
    for topic, base in (("one", [1.0, 0.0, 0.0]), ("two", [0.0, 1.0, 0.0])):
        for index in range(4):
            vectors[f"{topic} {index}"] = _unit([base[0] + index * 0.01, base[1] + index * 0.02, base[2]])
    vectors["lone a"] = _unit([0.0, 0.0, 1.0])
    vectors["lone b"] = _unit([-1.0, 0.0, 0.0])
    return vectors


def _concept(name: str, *sources: str, definition: str = "") -> dict[str, Any]:
    """One concept candidate, as the extraction stage hands them over."""
    return {
        "name": name,
        "sources": list(sources),
        "definitions": [definition] if definition else [],
    }


def _revisions_and_fillers() -> dict[str, list[float]]:
    """Four topics (three revisions each) and twelve concepts far from them.

    The four topics sit at a similarity of 0.85 from each other — above the
    clustering threshold, so they land in one cluster, and far below the
    revisions' 0.999, so the margin keeps them apart. The fillers sit in
    their own clusters and keep the topic cluster at exactly half the pool
    (24 concepts), below the dominant-cluster share.
    """
    bases = {
        "alpha": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "beta": [0.85, 0.5268, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "gamma": [0.85, 0.2416, 0.4681, 0.0, 0.0, 0.0, 0.0, 0.0],
        "delta": [0.85, 0.2416, 0.1477, 0.4442, 0.0, 0.0, 0.0, 0.0],
    }
    vectors: dict[str, list[float]] = {}
    for topic, base in bases.items():
        for revision in range(3):
            name = f"{topic} r{revision}"
            vectors[name] = _revision(base, revision) if revision else _unit(base)
    fillers = {
        "filler a": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "filler b": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "filler c": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "filler d": [0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "filler e": [0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "filler f": [0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        "filler g": [0.0, 0.7071, 0.7071, 0.0, 0.0, 0.0, 0.0, 0.0],
        "filler h": [0.0, 0.7071, -0.7071, 0.0, 0.0, 0.0, 0.0, 0.0],
        "filler i": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "filler j": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        "filler k": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "filler l": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    }
    for name, vec in fillers.items():
        vectors[name] = _unit(vec)
    return vectors


def _revision(base: list[float], axis: int) -> list[float]:
    """A near-copy of *base*: the same topic, nudged in its own direction."""
    delta = [0.0] * len(base)
    delta[axis % len(base)] = 0.02
    return _unit([component + shift for component, shift in zip(base, delta, strict=True)])


def _unit(vec: list[float]) -> list[float]:
    """A unit vector in the fake embedding space."""
    norm = math.sqrt(sum(component * component for component in vec))
    return [component / norm for component in vec]


@pytest.fixture
def _patched_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install the fake provider wherever the merge looks it up."""
    monkeypatch.setattr(
        "kompend.compilation.flows.assembly.make_provider",
        lambda _model: _FakeProvider(_VECTORS),
    )
