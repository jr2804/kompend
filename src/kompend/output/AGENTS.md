# DOX — kompend.output

<!-- on entry: loaded when agent enters src/kompend/output -->
<!-- parent: ../../../AGENTS.md | .agents/POLICIES.md, .agents/CODE.md, .agents/FILES.md, .agents/CHECKS.md -->

## Purpose

Tier 5 output — render a ``CompiledWiki`` into multiple formats (Markdown,
JSON, Typst). The markdown writer is OKF v0.2-compliant by default. Also
builds the wiki index page and serves wiki page previews.

## Ownership

- ``src/kompend/output/`` — all output writers, renderers, and wiki index

## Architecture

| Module | Contents |
|--------|----------|
| ``base.py`` | ``BaseOutputWriter`` ABC with plugin registry (``register`` / ``get``) |
| ``renderer.py`` | ``DocumentRenderer`` — canonical Markdown rendering (wenmode AST, deterministic output); ``format_output`` — explicit ``kompend lint format`` helper |
| ``markdown.py`` | ``MarkdownWriter`` — the single markdown writer (OKF v0.2-compliant bundle, portable relative links, §5.1 footnote attribution) |
| ``vault.py`` | ``VaultWriter`` — the vault-wide algorithm: stale-clearing, related-edge resolution, per-page write loop, index/log orchestration, copy-on-embed image portability (destination directory from the image's own source, or its ``attachment_owner`` for a split child's figure), and ``portablize_body_images`` — a figure cache path a page copied from its source text is copied into ``attachments/`` and rewritten relative, or dropped when no provenance entry names it |
| ``page.py`` | ``OkfPageMixin`` (canonical OKF v0.2 frontmatter, description cap, node quality) + body conversion (wikilinks, inline citations → footnotes, source/asset footnote definitions, provenance → ``sources``) |
| ``page_paths.py`` | Page layout vocabulary: ``PageLayoutMixin`` (``_KIND_FOLDERS`` / ``_folder_for_kind`` / ``_folder_for_doc``), ``is_asset_stub`` (attachment stubs quarantine into ``assets/``), ``bundle_path``, ``page_stem`` |
| ``surfaces.py`` | ``GeneratedSurfaceMixin`` — per-source summary pages (``summaries/``), ``references.md``, ``quality.md`` |
| ``reference_links.py`` | In-text citation markers → reference links (``rewrite_citation_links`` / ``rewrite_source_references`` return a ``RewriteResult``: text plus the markers that resolved), key index construction, ``format_bibliography_entry`` for the references page, and ``format_reference_line`` for a query answer's bibliography |
| ``json_writer.py`` | ``JsonWriter`` — JSON output |
| ``csl_bibtex.py`` | ``CSL_TO_BIBTEX_TYPE`` / ``DEFAULT_BIBTEX_ENTRY`` — the CSL type → BibTeX entry-type table, read-only data from a foreign specification (not a kompend vocabulary; do not turn it into an enum) |
| ``bibtex.py`` | ``reference_to_bibtex_entry`` / ``references_to_bibtex`` — BibTeX rendering, reading the table from ``csl_bibtex.py`` |
| ``typst.py`` | ``TypstWriter`` — Typst output |
| ``wiki_index.py`` | Wiki index page construction |
| ``models.py`` | Output-specific data models |
| ``pages/`` | Wiki page sub-renderers |
| ``pages/index.py`` | Vault-root index page rendering (portable catalog) |
| ``pages/overview.py`` | Overview page rendering |
| ``pages/log.py`` | Log page rendering (``LogStage`` enum, ``generate_log_entry`` via ``PageBuilder``) |

## Local Contracts

### Generation contract: prose pipes escaped

Raw-string markdown emission (renderer body, per-source summaries,
``overview.md``) runs through ``core.text.pipes.escape_prose_pipes`` before
the write; AST-built pages get equivalent escaping from wenmode's text-node
renderer. A literal ``|`` in kompend-emitted prose can never be misread as
GFM table structure (see `docs/architecture/decisions.md`).

### Write-time gate: the bundle is clean the moment it is written

Before any ``write_text``, the vault writer makes the bundle pass the cheap
deterministic checks - lint is the verification net, not the first fixer
(knox-qfg2):

1. **Wikilinks resolve at write time.** ``VaultWriter._apply_write_time_gate``
   runs ``convert_wikilinks`` over every node's content before documents are
   built: the learned alias map (``MetadataField.WIKILINK_ALIASES``) first,
   then the shared acceptance band
   (``core.text.matching.WIKILINK_ALIAS_ACCEPTANCE`` - the band lint's
   short-form-alias WARNING uses). Unresolvable targets stay raw
   ``[[target]]`` for the lint error path; learned/fuzzy resolutions are
   recorded (``WikilinkResolution``) and logged once per pass.
2. **Markdown is canonical.** Node pages run the lint FORMAT step's rumdl
   normalization (``MarkdownWriter._normalize_at_write_time``) before the
   write, with the vault's resolved config. Generated surfaces (``references.md``,
   ``index.md``, ``log.md``, ``summaries/*.md``, ``quality.md``) go through the
   same normalizer via ``VaultWriter._write_surface`` - a surface write must
   never bypass it with a bare ``write_text``.
3. **Reference integrity is checked, never silent.**
   ``check_reference_integrity`` (footnote uses vs definitions, same-page
   fragment anchors, fenced code skipped) runs before ``write_text``; issues
   are logged as one aggregated warning per pass, per-page detail at DEBUG,
   and left for lint.

### OKF v0.2 conformance

kompend emits OKF v0.2 bundles; OKF is a **compliance spec**, not an output
format, and `compile.output.format` only offers real formats (`markdown`,
`json`, `typst`). Spec: <https://github.com/GoogleCloudPlatform/knowledge-catalog/blob/main/okf/SPEC.md>.
User-facing guide: `docs/concepts/open-knowledge-format.md`.

1. **Frontmatter** is built once by `OkfPageMixin.okf_frontmatter()`
   (`page.py`; reachable as `VaultWriter.okf_frontmatter()`) — every writer
   delegates to it (single source of truth). Every concept file has
   parseable YAML with a non-empty `type` (§11.2).
2. **Trust fields** — `generated: {by, at}` (§5.2; `by` follows the §7 actor
   convention `kompend/<version>`) supersedes the v0.1 `timestamp`. `verified` is
   emitted only when a verification pass ran; `status` defaults to `stable`.
3. **Provenance fields are distinct** - `tags` is topic tags only (no filename
   overload), `source_files` is the kompend extension (provenance stems),
   `attachments` is the kompend extension listing vault-relative attachment
   paths mentioned by the page (`MetadataField.ATTACHMENTS` →
   `OkfField.ATTACHMENTS`; stamped by `stamp_attachment_mentions`), `model`
   is the kompend extension naming the model that generated the page
   (`OkfField.GENERATED_BY_MODEL`, absent for non-LLM pages), `sources`
   is OKF §5.1 structured objects `{id, resource, title, author}` from the
   reference store, never bare strings.
4. **Reserved filenames** — `index.md` and `log.md` follow §8/§9. `log.md` is
   date-grouped `## YYYY-MM-DD` headings, newest first, entries as
   `- [HH:mm:ss] **Action**: prose`; it is never wiped — compile, ingest, query,
   and lint all append (`LogStage`). Root `index.md` may declare
   `okf_version: "0.2"`.
5. **Consumers MUST tolerate** missing optional fields, unknown `type` values,
   unknown frontmatter keys, broken cross-links, and a missing `index.md`
   (§10, permissive consumption).
6. **Page kinds** — mandatory taxonomy plus configured extras; see
   `compilation/AGENTS.md` (page kinds).

## Rules

- Import from the package root: ``from kompend.output import MarkdownWriter``.
- The vault writer is assembled from mixins, one concern each:
  ``OkfPageMixin`` (``page.py``: how one page is written),
  ``PageLayoutMixin`` (``page_paths.py``: which folder a page lands in),
  ``GeneratedSurfaceMixin`` (``surfaces.py``: the non-page surfaces), and
  ``VaultWriter`` itself (``vault.py``: the vault-wide algorithm and the
  format hooks). Put new page rendering in the mixin that owns the concern
  instead of growing ``vault.py``.
- ``output/page_paths.py`` owns page-path *layout* only; artifact **names**
  come from ``core/paths.py``. Never invent a filename here.
- **One writer construction point.** Vault writers are built through
  `vault_writer_options` / `make_vault_writer` / `make_markdown_writer` so the
  resolved `references_file` and `assets_file` reach every site; an incremental
  `write_pages` pass never clears or rewrites untouched surfaces
  (`references.md`, index, summaries, quality, log).
- ``DocumentRenderer`` is the single path for per-page Markdown rendering;
  all generated output is additionally piped through ``rumdl fmt``
  (``format_output``) after write — no hand-rolled flavor converters.
- ``format_output`` passes explicit file paths to ``rumdl fmt`` in batches
  capped by a command-line char budget — Windows' ~32K spawn limit overflowed
  on large vaults (``WinError 206``); a failed batch stops the sweep and the
  earlier batches' changes are still reported.
- OKF is a **compliance spec**, not an output format: there is exactly one
  markdown writer, and it is OKF v0.2-compliant. Never add a second
  markdown variant for flavor/link-syntax reasons.
- **A page never references ``.kompend/``** — the cache is derived state and may be absent. Structured figures are copied on embed, and a figure reference the body itself carries (the source text names figures by their cache path, and a model copies that line) is rewritten by ``portablize_body_images`` into ``attachments/``; an unattributable one is dropped with a warning. The ``kompend-reference`` lint rule enforces the invariant.
- Links are portable, folder-relative markdown paths — resolved
  ``[[wikilinks]]`` become ``[title](path.md)`` (alias-aware: acronym,
  bare-prefix, and substring matches count as resolved). Unresolvable
  wikilinks stay as ``[[target]]`` so broken cross-links remain visible.
- Footnote definitions are emitted only for ids actually referenced in the
  body, ordered by first reference (MD066/MD067-clean).
- ``format_bibliography_entry`` emits one ``<a id="...">`` anchor per entry
  (Markdown has no portable anchor syntax); the shipped rumdl default allows
  the ``a`` element and nothing else under MD033.
- In-text citation markers become reference links only through
  ``reference_links.rewrite_citation_links``. It reports the markers that
  resolved, and ``VaultWriter`` records them as ``Reference.in_text_keys``
  (one store save per output pass, after the page loop). Numeric ``[1]``
  markers resolve by position only on a page drawn from one source; a page
  combining sources leaves them untouched — there is no single numbering —
  while key and author-year markers resolve across the union. Each link is
  page-relative to ``references.md`` (``../references.md#anchor`` from a kind
  folder; ``relativize``), the rewritten body is stored on the node so lint
  sees it, and ``wiki.metadata[REFERENCES_ANCHORS]`` carries the emitted ids.
- Importing this package auto-registers all built-in writers via
  ``BaseOutputWriter`` subclass registration.
- ``VaultWriter._load_verification`` reads the latest ``verification`` row from
  ``.kompend/kompend.db`` (``ORDER BY id DESC LIMIT 1``), not ``.kompend/verification.json``;
  a missing pass yields ``None`` and the quality page is skipped.
- The one-line description of a node is capped by
  ``display.description_max_chars`` — the writer takes it as
  ``description_max_chars`` (``VaultWriter.okf_description`` /
  ``okf_frontmatter``); the cap lives in the config, never in a literal
  (``truncate_description`` in ``core.models.wiki``).
