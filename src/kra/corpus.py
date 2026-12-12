"""Load the frozen corpus into plain records with body text and metadata."""

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


@dataclass
class Document:
    doc_id: str
    doc_type: str
    product: str
    status: str
    access_tier: str
    title: str
    body: str
    facts: list = field(default_factory=list)
    stale: bool = False
    form_id: str = ""


def _split_front_matter(text: str) -> tuple[str, str]:
    _, _, rest = text.split("---\n", 2)
    title_line, _, body = rest.lstrip("\n").partition("\n")
    return title_line.lstrip("# ").strip(), body.strip()


def load_documents(root: Path = RAW) -> list[Document]:
    """Policies, wiki and internal docs from the metadata index, plus tickets."""
    records = [json.loads(line) for line in (root / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
    docs = []
    for r in records:
        if r["doc_type"] == "ticket":
            continue
        text = (ROOT / r["path"]).read_text(encoding="utf-8")
        title, body = _split_front_matter(text)
        docs.append(Document(r["doc_id"], r["doc_type"], r["product"], r["status"], r["access_tier"],
                             title, body, r.get("facts", []), r.get("stale", False), r.get("form_id", "")))
    for line in (root / "tickets" / "tickets.jsonl").read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        body = f"Subject: {t['subject']}\nCustomer: {t['body']}\nResolution: {t['resolution']}"
        docs.append(Document(t["ticket_id"], "ticket", t["product"], t["status"], t["access_tier"],
                             t["subject"], body, t["facts"], t["stale"]))
    return docs
