"""kompend output tier.

Importing this package registers all built-in output writers
with the :class:`BaseOutputWriter` registry.
"""

from __future__ import annotations

from kompend.output.json_writer import JsonWriter
from kompend.output.markdown import MarkdownWriter, make_markdown_writer, make_vault_writer, vault_writer_options
from kompend.output.page_paths import node_bundle_path
from kompend.output.typst import TypstWriter

__all__ = [
    "JsonWriter",
    "MarkdownWriter",
    "TypstWriter",
    "make_markdown_writer",
    "make_vault_writer",
    "node_bundle_path",
    "vault_writer_options",
]
