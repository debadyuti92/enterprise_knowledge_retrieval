"""Retrieval pipelines built from a YAML version file (pipelines/<name>.yaml)."""

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
import yaml
from rank_bm25 import BM25Okapi

from kra.chunking import Chunk, fixed_chunks, structure_chunks
from kra.corpus import Document, load_documents
from kra.retrieval.embed import embed

ROOT = Path(__file__).resolve().parents[3]
INDEX_ROOT = ROOT / "data" / "processed" / "indexes"

TOKEN_RE = re.compile(r"[a-z0-9£][a-z0-9£.\-]*")


def tokenize(text: str) -> list[str]:
    """Keeps identifiers whole (AUT-2025-0417, 3.1) and also adds their parts."""
    out = []
    for tok in TOKEN_RE.findall(text.lower()):
        out.append(tok)
        if "-" in tok:
            out.extend(p for p in tok.split("-") if p)
    return out


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    text: str


@dataclass
class Pipeline:
    cfg: dict
    docs: dict = field(default_factory=dict)
    chunks: list = field(default_factory=list)
    collection: object = None
    bm25: object = None

    @property
    def name(self) -> str:
        return self.cfg["name"]

    @property
    def index_dir(self) -> Path:
        return INDEX_ROOT / self.name

    # ---------- build ----------
    def build(self, documents: list[Document]) -> None:
        self.docs = {d.doc_id: d for d in documents}
        chunker = fixed_chunks if self.cfg["chunker"] == "fixed" else structure_chunks
        chunks: list[Chunk] = []
        for d in documents:
            if self.cfg["chunker"] == "fixed":
                chunks.extend(fixed_chunks(d, self.cfg.get("chunk_size", 500), self.cfg.get("chunk_overlap", 50)))
            else:
                chunks.extend(chunker(d))
        self.chunks = chunks
        vectors = embed(self.cfg["dense_model"], [c.text for c in chunks])

        if self.index_dir.exists():
            for p in self.index_dir.rglob("*"):
                if p.is_file():
                    p.unlink()
        self.index_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.index_dir))
        try:
            client.delete_collection(f"kra_{self.name}")
        except Exception:
            pass
        self.collection = client.create_collection(f"kra_{self.name}", metadata={"hnsw:space": "cosine"})
        meta = [{"doc_id": c.doc_id, "status": self.docs[c.doc_id].status,
                 "access_tier": self.docs[c.doc_id].access_tier} for c in chunks]
        for i in range(0, len(chunks), 500):
            self.collection.add(ids=[c.chunk_id for c in chunks[i:i + 500]],
                                embeddings=vectors[i:i + 500],
                                documents=[c.text for c in chunks[i:i + 500]],
                                metadatas=meta[i:i + 500])
        if self.cfg["sparse"] == "bm25":
            self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
            with (self.index_dir / "bm25.pkl").open("wb") as fh:
                pickle.dump(self.bm25, fh)

    # ---------- query ----------
    def _dense(self, query: str, where: dict | None, n: int) -> list[Hit]:
        qv = embed(self.cfg["dense_model"], [query], is_query=True)[0]
        res = self.collection.query(query_embeddings=[qv], n_results=n, where=where)
        hits = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(Hit(cid, meta["doc_id"], 1 - dist, doc))
        return hits

    def _allowed(self, chunk_index: int, tier: str) -> bool:
        c = self.chunks[chunk_index]
        d = self.docs[c.doc_id]
        if self.cfg["filter_access"] and tier != "internal" and d.access_tier != "public":
            return False
        if self.cfg["filter_status"] and d.status != "current":
            return False
        return True

    def _bm25(self, query: str, tier: str, n: int) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = []
        for i in order:
            if not self._allowed(i, tier):
                continue
            c = self.chunks[i]
            hits.append(Hit(c.chunk_id, c.doc_id, float(scores[i]), c.text))
            if len(hits) >= n:
                break
        return hits

    def retrieve(self, query: str, user_tier: str = "customer", k: int = 5, rerank: bool = True) -> list[Hit]:
        """Returns the top chunks, best first. Deduplicate per doc in the caller if needed."""
        n = self.cfg["top_k_chunks"]
        where = None
        if self.cfg["filter_access"] or self.cfg["filter_status"]:
            conds = []
            if self.cfg["filter_access"] and user_tier != "internal":
                conds.append({"access_tier": "public"})
            if self.cfg["filter_status"]:
                conds.append({"status": "current"})
            where = conds[0] if len(conds) == 1 else {"$and": conds}
        dense = self._dense(query, where, n)
        if self.cfg["sparse"] == "bm25" and self.cfg["fusion"] == "rrf":
            sparse = self._bm25(query, user_tier, n)
            k_rrf = self.cfg.get("rrf_k", 60)
            fused: dict[str, float] = {}
            by_id: dict[str, Hit] = {}
            for ranked in (dense, sparse):
                for rank, h in enumerate(ranked, start=1):
                    fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (k_rrf + rank)
                    by_id.setdefault(h.chunk_id, h)
            candidates = [by_id[c] for c in sorted(fused, key=fused.get, reverse=True)][:n]
        else:
            candidates = dense
        if rerank and self.cfg["reranker"] != "none" and candidates:
            from kra.retrieval.rerank import rerank
            return rerank(self.cfg["reranker"], query, candidates)[:k]
        return candidates[:k]


def load_pipeline(name: str) -> Pipeline:
    cfg = yaml.safe_load((ROOT / "pipelines" / f"{name}.yaml").read_text(encoding="utf-8"))
    return Pipeline(cfg)


def open_pipeline(name: str) -> Pipeline:
    """Load a built pipeline's indexes from disk (no rebuild)."""
    p = load_pipeline(name)
    client = chromadb.PersistentClient(path=str(p.index_dir))
    p.collection = client.get_collection(f"kra_{p.name}")
    p.docs = {d.doc_id: d for d in load_documents()}
    p.chunks = _rebuild_chunks(p)
    if p.cfg["sparse"] == "bm25":
        with (p.index_dir / "bm25.pkl").open("rb") as fh:
            p.bm25 = pickle.load(fh)
    return p


def _rebuild_chunks(p: Pipeline) -> list[Chunk]:
    """Chunks are deterministic from the corpus, so they are regenerated rather than stored."""
    documents = list(p.docs.values())
    out: list[Chunk] = []
    for d in documents:
        if p.cfg["chunker"] == "fixed":
            out.extend(fixed_chunks(d, p.cfg.get("chunk_size", 500), p.cfg.get("chunk_overlap", 50)))
        else:
            out.extend(structure_chunks(d))
    return out
