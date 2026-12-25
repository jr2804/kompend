"""Attachment (supplementary file) ingestion for the kompend pipeline.

Attachments are user-registered files that belong to a source but are not
ingested by default (photos, binaries, etc.). They are tracked
by the ``attachment_manifest`` table of ``.kompend/kompend.db`` and live under
``attachments/<source-slug>/``.

Only attachments explicitly marked ``ingestible`` are processed at compile
time. Non-binary (text) attachments — markdown, plain text, source code, any
unknown text suffix — are parsed through the standard parser; PNG/JPG
attachments are captioned via a VLM (if configured).
"""

from __future__ import annotations

import time
from pathlib import Path

from binaryornot.check import is_binary

from kompend.agents.decision import FigureRelevanceAgent, FigureRelevanceDeps
from kompend.agents.vlm import VlmAgent, VlmDeps, caption_prompt_identity
from kompend.core.cache.store import CacheStore
from kompend.core.config.rumdl import resolve_rumdl_config
from kompend.core.models import CompiledWiki, DocumentElement, ElementType, ParsedDocument
from kompend.core.models.attachments import IMAGE_EXTENSIONS, Attachment, AttachmentManifest, AttachmentStatus
from kompend.core.models.elements import element_text
from kompend.core.models.enums import MetadataField
from kompend.core.models.metadata import meta_str_list
from kompend.core.paths import ATTACHMENTS_DIR_NAME, VaultPaths, safe_stem
from kompend.core.pipeline.ingest import restore_source_path
from kompend.core.pipeline.reasons import reason_code_for
from kompend.core.reporting.ledger import StageLedger
from kompend.core.text.encoding import normalize_to_utf8_path
from kompend.core.text.rumdl import normalize_element_markdown
from kompend.core.types import ReasonCode, StageOutcome
from kompend.core.verbosity import is_verbose
from kompend.llm.decision import FigureRelevanceVerdict
from kompend.logging import get_logger
from kompend.preprocessing.parsers.base import DocumentParser
from kompend.resolution.image_heuristics import HeuristicConfig, ImageRelevance, assess_image
from kompend.types import JSONDict

#: Cache layer for caption + verdict outcomes. Keyed by the image digest, the
#: caption prompt and (unless ``compile.cache_ignore_model``) the VLM model —
#: the three inputs that decide what the caption and the verdict say.
_CAPTION_LAYER = "caption"

logger = get_logger(__name__)


def stamp_attachment_mentions(base_dir: Path, wiki: CompiledWiki) -> int:
    """Stamp an ``attachments`` mention onto nodes derived from a source with attachments.

    Every mode gets this: ``off`` stores the file and mentions it,
    ``index-only`` and ``full-ingest`` mention it on top of their deeper
    processing. A node's provenance stems name its sources; a stem with
    manifest entries collects their vault-relative paths, so the OKF
    frontmatter (``attachments`` extension key) can tell the reader which
    supplementary files exist without opening ``attachments/``.

    Returns the number of nodes stamped.
    """
    manifest = AttachmentManifest(VaultPaths(base_dir).attachments_manifest_file)
    entries = manifest.read_all()
    if not entries:
        return 0

    by_source: dict[str, list[str]] = {}
    for att in entries.values():
        by_source.setdefault(att.source, []).append(f"{ATTACHMENTS_DIR_NAME}/{att.path}")

    stamped = 0
    for node in wiki.nodes:
        provenance = meta_str_list(node.metadata.get(MetadataField.PROVENANCE))
        stems = {safe_stem(p) for p in provenance if p}
        hits = sorted({path for stem in stems for path in by_source.get(stem, [])})
        if hits:
            node.metadata[MetadataField.ATTACHMENTS] = hits
            stamped += 1
    if stamped:
        logger.info("Mentioned attachments on %d page(s)", stamped)
    return stamped


def iter_ingestible_attachments(vp: VaultPaths) -> list[Attachment]:
    """Read the manifest and return all ingestible attachments on disk.

    Returns:
        List of :class:`Attachment` entries with ``ingestible=True`` that
        exist in the attachments directory. Missing files are logged and
        skipped.
    """
    manifest = AttachmentManifest(vp.attachments_manifest_file)
    if not manifest.exists():
        return []

    ingestible = []
    for att in manifest.read_all().values():
        if not att.ingestible:
            continue
        att_file = vp.attachments_dir / att.path
        if att_file.exists():
            ingestible.append(att)
        else:
            logger.warning("Attachment file missing, skipping: %s", att_file)
    return ingestible


def ingest_attachment(
    vp: VaultPaths,
    att: Attachment,
    parser: DocumentParser,
    *,
    vlm_captioner: VlmAgent | None = None,
    vlm_model: str | None = None,
    figure_gate: FigureRelevanceAgent | None = None,
    ledger: StageLedger | None = None,
    cache: CacheStore | None = None,
    ignore_model: bool = False,
    heuristics: HeuristicConfig | None = None,
    outcomes: dict[str, int] | None = None,
) -> ParsedDocument | None:
    """Ingest a single attachment through the parser pipeline.

    Text/markdown files are parsed via the standard parser after
    auto-normalizing their encoding (UTF-8 pass-through; non-UTF-8
    re-encoded to ``vp.cache_dir / "encoding" / <hash>.utf8``).
    PNG/JPG files are captioned via the VLM captioner (which must be
    provided).

    Args:
        vp: Vault paths.
        att: The attachment to ingest.
        parser: Document parser for text files.
        vlm_captioner: Optional VLM captioner for image files.
        vlm_model: The VLM model name, recorded as ``judge_model`` on
            ledger rows for image captions.
        figure_gate: Optional relevance gate for image attachments. An
            attachment has no surrounding prose, so the verdict is taken on
            the caption alone - the one piece of text evidence a standalone
            figure has. The verdict is stamped on the document
            (``MetadataField.FIGURE_VERDICT``) for the stub builder.
        ledger: Optional per-item ledger; the attempt's outcome is recorded
            as stage ``attachment`` (recording never raises).
        cache: Optional cache store. When given, an image's caption and
            verdict are keyed by the image digest, the caption prompt and
            (unless ``ignore_model``) the model, so a re-run replays them
            instead of paying the VLM again.
        ignore_model: Drop the model from the caption cache key
            (``compile.cache_ignore_model``).
        heuristics: Optional model-free pre-filter. A confident ``DROP``
            skips the VLM entirely; everything else reaches it.
        outcomes: Optional counter, incremented per terminal
            :class:`AttachmentStatus` value so the caller can report one
            run-level line instead of one log line per image.

    Returns:
        A parsed document, or ``None`` on failure/skip.
    """
    att_file = vp.attachments_dir / att.path
    if not att_file.exists():
        logger.error("Attachment file not found: %s", att_file, extra={"reason_code": ReasonCode.CORRUPT_CACHE})
        if ledger is not None:
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.FAILED,
                reason_code=ReasonCode.CORRUPT_CACHE,
                detail=f"file not found: {att_file}",
                size_bytes=_size_of(att_file),
            )
        return None

    ext = att_file.suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        if vlm_captioner is None:
            logger.warning(
                "Image attachment '%s' requires VLM captioning but VLM is not configured; skipping.",
                att.filename,
                extra={"reason_code": ReasonCode.NO_PARSER},
            )
            if ledger is not None:
                ledger.record(
                    att.path,
                    "attachment",
                    outcome=StageOutcome.SKIPPED,
                    reason_code=ReasonCode.NO_PARSER,
                    detail="image attachment without a VLM captioner",
                    size_bytes=_size_of(att_file),
                )
            return None
        return _ingest_image(
            att_file,
            att,
            vlm_captioner=vlm_captioner,
            vlm_model=vlm_model,
            figure_gate=figure_gate,
            ledger=ledger,
            cache=cache,
            ignore_model=ignore_model,
            heuristics=heuristics,
            outcomes=outcomes,
        )

    # Non-image attachments: any non-binary file is text. The configured backend
    # is what decides which text extensions it claims — parsecraft's native-text
    # backend covers the whole text family (.c/.h/.cpp, source code, unknown
    # suffixes). A non-binary attachment whose extension the backend does not
    # claim raises in the parser and is skipped by the handler below.
    if is_binary(str(att_file)):
        logger.warning("Unsupported attachment type '%s', skipping: %s", ext, att.filename, extra={"reason_code": ReasonCode.NO_PARSER})
        if ledger is not None:
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.SKIPPED,
                reason_code=ReasonCode.NO_PARSER,
                detail=f"unsupported attachment type: {ext}",
                size_bytes=_size_of(att_file),
            )
        return None
    return _parse_text(att_file, att, parser, vp.cache_dir, ledger=ledger, size_bytes=_size_of(att_file))


def _ingest_image(
    att_file: Path,
    att: Attachment,
    *,
    vlm_captioner: VlmAgent,
    vlm_model: str | None,
    figure_gate: FigureRelevanceAgent | None,
    ledger: StageLedger | None,
    cache: CacheStore | None,
    ignore_model: bool,
    heuristics: HeuristicConfig | None,
    outcomes: dict[str, int] | None,
) -> ParsedDocument | None:
    """Caption one image through the cascade: heuristics -> VLM -> gate -> cache.

    The order is what makes a run affordable: a confident heuristic ``DROP``
    costs no model call, a caption is reused on the next run instead of
    recomputed, and the relevance gate only ever sees a caption that exists.
    Every terminal outcome is counted into ``outcomes`` so the caller can
    report one line for hundreds of images.
    """
    size_bytes = _size_of(att_file)

    if heuristics is not None and heuristics.enabled:
        heuristic = assess_image(str(att_file), heuristics)
        if heuristic.decision is ImageRelevance.DROP and heuristic.confidence >= heuristics.min_confidence:
            logger.debug(
                "Dropped image attachment '%s' before the VLM: %s (confidence %.2f)",
                att.filename,
                heuristic.reason,
                heuristic.confidence,
            )
            if ledger is not None:
                ledger.record(
                    att.path,
                    "attachment",
                    outcome=StageOutcome.SKIPPED,
                    reason_code=ReasonCode.VLM_FILTERED,
                    detail=f"heuristic drop: {heuristic.reason}",
                    size_bytes=size_bytes,
                )
            _count_outcome(outcomes, AttachmentStatus.IGNORED_HEURISTICS)
            return None

    deps = None if cache is None else _caption_deps(att, vlm_model, ignore_model=ignore_model)
    if cache is not None and deps is not None:
        cached = cache.get_dict(_CAPTION_LAYER, deps)
        if cached is not None:
            return _replay_caption(
                cached,
                att,
                att_file,
                figure_gate=figure_gate,
                ledger=ledger,
                size_bytes=size_bytes,
                vlm_model=vlm_model,
                outcomes=outcomes,
            )

    doc = _caption_image(att_file, att, vlm_captioner, vlm_model=vlm_model, ledger=ledger, size_bytes=size_bytes)
    if doc is None:
        # A model-side skip is an outcome, not a failure: cache it so the next
        # run does not pay for the same blank image again.
        if cache is not None and deps is not None:
            cache.set(_CAPTION_LAYER, deps, {"caption": "", "status": AttachmentStatus.IGNORED_VLM.value})
        _count_outcome(outcomes, AttachmentStatus.IGNORED_VLM)
        return None

    verdict: str | None = None
    if figure_gate is not None:
        verdict = _stamp_figure_verdict(doc, figure_gate, ledger=ledger, source=att.path, size_bytes=size_bytes)
    status = AttachmentStatus.OK if verdict in (None, FigureRelevanceVerdict.INFORMATIVE.value) else AttachmentStatus.IGNORED_DECISION_MODEL
    doc.metadata[MetadataField.ATTACHMENT_STATUS] = status.value
    _count_outcome(outcomes, status)
    if cache is not None and deps is not None:
        cache.set(
            _CAPTION_LAYER,
            deps,
            {"caption": _caption_of(doc), MetadataField.FIGURE_VERDICT: verdict or "", "status": status.value},
        )
    return doc


def _caption_deps(att: Attachment, vlm_model: str | None, *, ignore_model: bool) -> dict[str, str]:
    """Cache identity for one caption: the image bytes, the prompt, the model.

    ``content_digest`` is the manifest's digest of the file bytes, so a
    replaced image misses even when its path is unchanged. ``ignore_model``
    (``compile.cache_ignore_model``) keeps a model switch from invalidating
    every caption - the same trade every other cache layer offers.
    """
    deps = {"image": att.content_digest or att.path, "prompt": caption_prompt_identity()}
    if not ignore_model:
        deps["vlm_model"] = vlm_model or ""
    return deps


def _caption_of(doc: ParsedDocument) -> str:
    """The caption text a synthetic caption document carries."""
    return next((element_text(el.content) for el in doc.elements if element_text(el.content)), "")


def _replay_caption(
    payload: JSONDict,
    att: Attachment,
    att_file: Path,
    *,
    figure_gate: FigureRelevanceAgent | None,
    ledger: StageLedger | None,
    size_bytes: int | None,
    vlm_model: str | None,
    outcomes: dict[str, int] | None,
) -> ParsedDocument | None:
    """Rebuild a captioned document from a cached caption, verdict and status."""
    status = _status_from_payload(payload)
    caption = str(payload.get("caption") or "")
    if not caption:
        logger.debug("Attachment '%s' replayed from the caption cache: %s", att.filename, status.value)
        if ledger is not None:
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.SKIPPED,
                reason_code=ReasonCode.EMPTY_EXTRACTION,
                detail=f"caption cache: {status.value}",
                judge_model=vlm_model,
                size_bytes=size_bytes,
            )
        _count_outcome(outcomes, status)
        return None

    doc = ParsedDocument(
        source_file=att_file,
        title=att.filename,
        elements=[DocumentElement(type=ElementType.TEXT, content=caption)],
    )
    _tag_metadata(doc, att)
    doc.metadata["asset_type"] = "image_caption"
    doc.metadata[MetadataField.ATTACHMENT_STATUS] = status.value
    verdict = str(payload.get(MetadataField.FIGURE_VERDICT) or "")
    if verdict:
        doc.metadata[MetadataField.FIGURE_VERDICT] = verdict
    elif figure_gate is not None:
        # The gate was unavailable when the caption was cached. It is cheap to
        # ask again - the caption is its whole input - so a recovered gate
        # upgrades the replay instead of leaving the figure unjudged forever.
        verdict = _stamp_figure_verdict(doc, figure_gate, ledger=ledger, source=att.path, size_bytes=size_bytes) or ""
        if verdict:
            status = AttachmentStatus.OK if verdict == FigureRelevanceVerdict.INFORMATIVE.value else AttachmentStatus.IGNORED_DECISION_MODEL
            doc.metadata[MetadataField.ATTACHMENT_STATUS] = status.value
    _count_outcome(outcomes, status)
    if ledger is not None:
        ledger.record(
            att.path,
            "attachment",
            outcome=StageOutcome.OK,
            detail="caption cache hit",
            judge_model=vlm_model,
            size_bytes=size_bytes,
        )
    return doc


def _count_outcome(outcomes: dict[str, int] | None, status: AttachmentStatus) -> None:
    """Increment the run-level tally for one terminal attachment status."""
    if outcomes is not None:
        outcomes[status.value] = outcomes.get(status.value, 0) + 1


def _status_from_payload(payload: JSONDict) -> AttachmentStatus:
    """The cached status, tolerating a payload written by an older schema."""
    raw = payload.get("status")
    try:
        return AttachmentStatus(str(raw)) if raw else AttachmentStatus.OK
    except ValueError:
        return AttachmentStatus.OK


def _stamp_figure_verdict(
    doc: ParsedDocument,
    gate: FigureRelevanceAgent,
    *,
    ledger: StageLedger | None,
    source: str,
    size_bytes: int | None = None,
) -> str | None:
    """Ask the gate what the captioned figure is worth; stamp the verdict.

    A standalone attachment has no surrounding prose, so its caption is the
    whole of the evidence. A failed classification stamps nothing — the
    document then reads as informative downstream, which is the conservative
    direction (a page is kept rather than silently dropped). The failure is
    still counted: one DEGRADED ledger row under ``DECISION_FALLBACK``, so
    the run report says how many figures went in unjudged instead of a
    constant. (A deliberate ``marginal``/decorative verdict is different —
    the gate ran; only a gate that could not run counts here.)
    """
    caption = next((element_text(el.content) for el in doc.elements if element_text(el.content)), "")
    try:
        verdict = gate.run(FigureRelevanceDeps(context=caption)).verdict
    except Exception as exc:
        # Debug, not a warning: the breaker already warned once for the whole
        # run ("Model 'X' is dead for the rest of this run"), and one warning
        # per figure would put the hundreds back. The count is the ledger
        # row below.
        logger.debug(
            "Relevance gate unavailable (%s) - keeping figure '%s' without a verdict",
            exc,
            doc.title,
            extra={"reason_code": ReasonCode.DECISION_FALLBACK},
            exc_info=is_verbose(),
        )
        if ledger is not None:
            ledger.record(
                source,
                "attachment",
                outcome=StageOutcome.DEGRADED,
                reason_code=ReasonCode.DECISION_FALLBACK,
                detail=f"relevance gate could not run: {exc}",
                size_bytes=size_bytes,
            )
        return None
    doc.metadata[MetadataField.FIGURE_VERDICT] = verdict.value
    return verdict.value


def _size_of(path: Path) -> int | None:
    """File size for ledger rows; ``None`` when the file is unreadable."""
    try:
        return path.stat().st_size
    except OSError:
        return None


def _parse_text(
    att_file: Path,
    att: Attachment,
    parser: DocumentParser,
    cache_dir: Path,
    *,
    ledger: StageLedger | None = None,
    size_bytes: int | None = None,
) -> ParsedDocument | None:
    """Parse a text/markdown attachment via the standard parser.

    The path passed to the parser is the UTF-8-normalized sibling of
    *att_file* (see :func:`normalize_to_utf8_path`); the document is
    re-pointed at *att_file* right after parsing so citations and manifests
    never reference the encoding cache.
    """
    try:
        parse_target, _encoding = normalize_to_utf8_path(att_file, cache_dir)
        doc = parser.parse(parse_target)
        restore_source_path(doc, parse_target=parse_target, source_file=att_file)
        # Same part-level markdown normalisation as parse-tier sources.
        normalize_element_markdown(doc.elements, rumdl_config=resolve_rumdl_config(cache_dir.parent.parent))
        doc.title = doc.title or att.filename
        _tag_metadata(doc, att)
        if ledger is not None:
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.OK,
                detail=_encoding,
                size_bytes=size_bytes,
            )
        return doc
    except Exception as exc:
        logger.debug("Failed to parse attachment %s", att_file, exc_info=is_verbose())
        if ledger is not None:
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.FAILED,
                reason_code=reason_code_for(exc),
                detail=str(exc),
                size_bytes=size_bytes,
            )
        return None


def _caption_image(
    att_file: Path,
    att: Attachment,
    vlm_captioner: VlmAgent,
    *,
    vlm_model: str | None = None,
    ledger: StageLedger | None = None,
    size_bytes: int | None = None,
) -> ParsedDocument | None:
    """Caption an image attachment via the VLM.

    Produces a synthetic document whose single text element holds the
    VLM-generated description.
    """
    caption_start = time.perf_counter()
    try:
        caption = vlm_captioner.run(
            VlmDeps(
                image_file=str(att_file),
                source_id=f"attachment-{att.filename}",
            )
        )
        if not caption or caption.strip().upper() == "SKIP":
            # One run-level line reports the tally (the caller counts the
            # outcome); a warning per image would put hundreds back. The
            # ledger row keeps the individual reason code.
            logger.debug("VLM returned empty caption for %s", att.filename, extra={"reason_code": ReasonCode.EMPTY_EXTRACTION})
            if ledger is not None:
                ledger.record(
                    att.path,
                    "attachment",
                    outcome=StageOutcome.DEGRADED,
                    duration_ms=(time.perf_counter() - caption_start) * 1000.0,
                    reason_code=ReasonCode.EMPTY_EXTRACTION,
                    judge_model=vlm_model,
                    size_bytes=size_bytes,
                )
            return None
    except Exception as exc:
        logger.debug("Failed to caption image %s: %s", att_file, exc, exc_info=is_verbose())
        if ledger is not None:
            ledger.record(
                att.path,
                "attachment",
                outcome=StageOutcome.FAILED,
                duration_ms=(time.perf_counter() - caption_start) * 1000.0,
                reason_code=reason_code_for(exc),
                detail=str(exc),
                judge_model=vlm_model,
                size_bytes=size_bytes,
            )
        return None

    if ledger is not None:
        ledger.record(
            att.path,
            "attachment",
            outcome=StageOutcome.OK,
            duration_ms=(time.perf_counter() - caption_start) * 1000.0,
            judge_model=vlm_model,
            size_bytes=size_bytes,
        )

    doc = ParsedDocument(
        source_file=att_file,
        title=att.filename,
        elements=[
            DocumentElement(
                type=ElementType.TEXT,
                content=caption,
            )
        ],
    )
    _tag_metadata(doc, att)
    doc.metadata["asset_type"] = "image_caption"
    return doc


def _tag_metadata(doc: ParsedDocument, att: Attachment) -> None:
    """Stamp source-asset metadata onto a parsed document.

    The metadata is also propagated onto every element so downstream
    chunking/indexing can distinguish attachment content.
    """
    if not doc.metadata:
        doc.metadata = {}
    doc.metadata.update(
        {
            "source_asset": True,
            "parent_source": att.source,
            "asset_file": att.path,
        }
    )
    for el in doc.elements:
        if not el.metadata:
            el.metadata = {}
        el.metadata.update(
            {
                "source_asset": True,
                "parent_source": att.source,
                "asset_file": att.path,
            }
        )


__all__ = [
    "ingest_attachment",
    "iter_ingestible_attachments",
]
