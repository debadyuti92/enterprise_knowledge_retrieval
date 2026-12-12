"""Chunking strategies.

v1 (baseline): fixed character windows, identical for every source type.
v2 (structure-aware): policies split per clause, wiki per section, tickets as one unit,
guides per document. The document title is prepended to every chunk so each chunk
is understandable on its own.
"""

import re
from dataclasses import dataclass

from kra.corpus import Document

SHORT_SECTION_CHARS = 200
CLAUSE_RE = re.compile(r"^(\d+\.\d+)\s+(.+)$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    section: str


def fixed_chunks(doc: Document, size: int = 500, overlap: int = 50) -> list[Chunk]:
    text = f"{doc.title}\n{doc.body}"
    out, start, i = [], 0, 0
    while start < len(text):
        piece = text[start:start + size]
        out.append(Chunk(f"{doc.doc_id}#f{i}", doc.doc_id, piece, f"window {i}"))
        start += size - overlap
        i += 1
    return out


def structure_chunks(doc: Document) -> list[Chunk]:
    if doc.doc_type in ("policy", "rider", "internal"):
        chunks = []
        for line in doc.body.splitlines():
            m = CLAUSE_RE.match(line.strip())
            if m:
                clause, _ = m.groups()
                chunks.append(Chunk(f"{doc.doc_id}#c{clause}", doc.doc_id,
                                    f"{doc.title} | Form {doc.form_id} | Clause {clause}\n{line.strip()}", f"clause {clause}"))
        if chunks:
            return chunks
    if doc.doc_type == "wiki":
        parts = re.split(r"^## ", doc.body, flags=re.MULTILINE)
        sections = []  # (index, heading, text)
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            heading = part.splitlines()[0] if i > 0 else "Overview"
            sections.append([i, heading, part])
        # short sections (boilerplate footers) are merged into the section before them, so they
        # do not become standalone chunks that match generic questions
        merged = []
        for sec in sections:
            if merged and len(sec[2]) < SHORT_SECTION_CHARS:
                merged[-1][2] += "\n\n" + sec[2]
            else:
                merged.append(sec)
        return [Chunk(f"{doc.doc_id}#s{i}", doc.doc_id, f"{doc.title} | {heading}\n{text}", heading)
                for i, heading, text in merged]
    # tickets, guides and anything without clause structure: one unit per document
    return [Chunk(f"{doc.doc_id}#all", doc.doc_id, f"{doc.title}\n{doc.body}", "full")]
