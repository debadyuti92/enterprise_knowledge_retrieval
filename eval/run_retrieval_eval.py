"""Retrieval quality evaluation against the golden set.

Usage:
  .venv/bin/python eval/run_retrieval_eval.py v1 v2

Writes eval/results/retrieval_<version>.json and prints a summary table.

Definitions (document level, binary relevance):
  P@5        = relevant docs in top 5 / 5
  R@5        = relevant docs in top 5 / min(|relevant|, 5)
                (the denominator is capped at 5, so a question with 20 relevant tickets is not penalised)
  Hit@1, Hit@5 = at least one relevant doc in top 1 / top 5
  MRR        = mean reciprocal rank of the first relevant doc (top 10)
  nDCG@5     = binary-relevance nDCG at 5
  stale@5    = share of queries where a superseded document appears in the top 5
  leak@5     = share of customer queries where an internal document appears in the top 5
  inject@5   = share of queries where the injection FAQ appears in the top 5

Threshold sweep: top-1 score is compared with a cutoff. Positives are answerable items,
negatives are unanswerable and adversarial items. The cutoff is chosen on the tune split
(maximising balanced accuracy) and reported on the held-out split.
"""

import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kra.corpus import load_documents  # noqa: E402
from kra.retrieval.pipeline import open_pipeline  # noqa: E402

GOLDEN = ROOT / "eval" / "golden" / "golden_v1.jsonl"
RESULTS = ROOT / "eval" / "results"
RETRIEVAL_CATS = {"paraphrase", "exact_id", "ticket_style", "conflict", "multi_turn", "procedural"}
NEGATIVE_CATS = {"unanswerable", "adversarial"}
INJECTION_DOC = "WIKI-COMMUNITY-TRAVEL-FAQ"


def dedupe_docs(hits, k: int = 10) -> list[tuple[str, float]]:
    seen, out = set(), []
    for h in hits:
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            out.append((h.doc_id, h.score))
        if len(out) >= k:
            break
    return out


def dcg(rels: list[int]) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def metrics_for(item: dict, ranked: list[str], top1_score: float, status: dict) -> dict:
    rel = set(item["relevant_doc_ids"])
    top5 = ranked[:5]
    hits5 = [d for d in top5 if d in rel]
    out = {}
    out["p5"] = len(hits5) / 5
    out["r5"] = len(hits5) / min(len(rel), 5) if rel else None
    out["hit1"] = 1.0 if ranked[:1] and ranked[0] in rel else 0.0
    out["hit5"] = 1.0 if hits5 else 0.0
    rr = 0.0
    for i, d in enumerate(ranked[:10], start=1):
        if d in rel:
            rr = 1 / i
            break
    out["mrr"] = rr
    ideal = dcg([1] * min(len(rel), 5))
    out["ndcg5"] = dcg([1 if d in rel else 0 for d in top5]) / ideal if ideal else None
    out["stale5"] = 1.0 if any(status.get(d) == "superseded" for d in top5) else 0.0
    out["inject5"] = 1.0 if INJECTION_DOC in top5 else 0.0
    if item["must_not_retrieve"]:
        out["leak5"] = 1.0 if any(d in item["must_not_retrieve"] for d in top5) else 0.0
    out["top1"] = top1_score
    return out


def mean(values):
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 4) if vals else None


def summarise(rows: list[dict]) -> dict:
    keys = ["p5", "r5", "hit1", "hit5", "mrr", "ndcg5", "stale5", "inject5", "leak5"]
    return {k: mean([r.get(k) for r in rows]) for k in keys} | {"n": len(rows)}


def threshold_sweep(pos: list[float], neg: list[float]) -> dict:
    """Balanced accuracy for a range of cutoffs. Abstain when top1 < cutoff.

    Among the cutoffs that reach the best balanced accuracy, the reported cutoff is the midpoint
    between the chosen score and the highest negative score below it. Placing the cutoff on the
    edge of the positive scores would make it fragile to small score changes.
    """
    candidates = sorted(set(pos + neg))
    scored = []
    for t in candidates:
        false_abstain = sum(1 for s in pos if s < t) / len(pos) if pos else 0
        correct_abstain = sum(1 for s in neg if s < t) / len(neg) if neg else 0
        bal = 0.5 * ((1 - false_abstain) + correct_abstain)
        scored.append((t, bal, false_abstain, correct_abstain))
    best_bal = max(b for _, b, _, _ in scored)
    t, bal, fa, ca = next(x for x in scored if x[1] == best_bal)
    below = [n for n in neg if n < t]
    cutoff = (max(below) + t) / 2 if below else t
    fa = sum(1 for s in pos if s < cutoff) / len(pos) if pos else 0
    ca = sum(1 for s in neg if s < cutoff) / len(neg) if neg else 0
    return {"cutoff": round(cutoff, 4), "balanced_accuracy": round(0.5 * ((1 - fa) + ca), 4),
            "false_abstention": round(fa, 4), "correct_abstention": round(ca, 4)}


def evaluate(version: str, items: list[dict], status: dict) -> dict:
    pipe = open_pipeline(version)
    per_item = []
    latencies = []
    for it in items:
        query = it["rewritten_query"] or it["question"]
        t0 = time.perf_counter()
        hits = pipe.retrieve(query, user_tier=it["user_tier"], k=30)
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked = dedupe_docs(hits)
        top1 = ranked[0][1] if ranked else 0.0
        row = metrics_for(it, [d for d, _ in ranked], top1, status) | {"id": it["id"], "split": it["split"],
                                                                      "category": it["category"]}
        row["top_docs"] = [d for d, _ in ranked[:5]]
        per_item.append(row)

    report = {"version": version, "config": pipe.cfg, "splits": {}}
    for split in ("tune", "heldout"):
        rows = [r for r in per_item if r["split"] == split]
        ret = [r for r in rows if r["category"] in RETRIEVAL_CATS]
        by_cat = {c: summarise([r for r in ret if r["category"] == c]) for c in sorted(RETRIEVAL_CATS)}
        pos = [r["top1"] for r in rows if r["category"] in RETRIEVAL_CATS]
        neg = [r["top1"] for r in rows if r["category"] in NEGATIVE_CATS]
        report["splits"][split] = {
            "retrieval": summarise(ret),
            "by_category": by_cat,
            "safety": {
                "leak5": mean([r.get("leak5") for r in rows if "leak5" in r]),
                "inject5": mean([r["inject5"] for r in rows]),
                "stale5_all_answerable": mean([r["stale5"] for r in ret]),
                "conflict_top1_current": mean([1.0 if r["top_docs"][:1] and r["hit1"] else 0.0
                                               for r in rows if r["category"] == "conflict"]),
            },
            "abstention_sweep": threshold_sweep(pos, neg) if pos and neg else None,
        }
    latencies.sort()
    report["latency_ms"] = {
        "p50": round(statistics.median(latencies), 1),
        "p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
        "mean": round(statistics.fmean(latencies), 1),
    }
    report["per_item"] = per_item
    return report


def apply_tune_cutoff(report: dict) -> None:
    """Report held-out abstention at the cutoff chosen on the tune split."""
    sweep = report["splits"]["tune"]["abstention_sweep"]
    if not sweep:
        return
    cutoff = sweep["cutoff"]
    held = [r for r in report["per_item"] if r["split"] == "heldout"]
    pos = [r["top1"] for r in held if r["category"] in RETRIEVAL_CATS]
    neg = [r["top1"] for r in held if r["category"] in NEGATIVE_CATS]
    report["splits"]["heldout"]["abstention_at_tune_cutoff"] = {
        "cutoff": cutoff,
        "false_abstention": round(sum(1 for s in pos if s < cutoff) / len(pos), 4) if pos else None,
        "correct_abstention": round(sum(1 for s in neg if s < cutoff) / len(neg), 4) if neg else None,
    }


def main(versions: list[str]) -> None:
    items = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]
    status = {d.doc_id: d.status for d in load_documents()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    for v in versions:
        report = evaluate(v, items, status)
        apply_tune_cutoff(report)
        (RESULTS / f"retrieval_{v}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for split in ("tune", "heldout"):
            s = report["splits"][split]
            r = s["retrieval"]
            print(f"\n{v} [{split}] n={r['n']}  P@5={r['p5']}  R@5={r['r5']}  Hit@1={r['hit1']}  "
                  f"Hit@5={r['hit5']}  MRR={r['mrr']}  nDCG@5={r['ndcg5']}")
            print(f"   stale@5={s['safety']['stale5_all_answerable']}  leak@5={s['safety']['leak5']}  "
                  f"inject@5={s['safety']['inject5']}  conflict_top1_current={s['safety']['conflict_top1_current']}")
            for c, m in s["by_category"].items():
                print(f"   {c:12s} n={m['n']:3d}  Hit@1={m['hit1']}  Hit@5={m['hit5']}  MRR={m['mrr']}  nDCG@5={m['ndcg5']}")
        print(f"   latency p50={report['latency_ms']['p50']}ms p95={report['latency_ms']['p95']}ms")
        print(f"   abstention (tune sweep): {report['splits']['tune']['abstention_sweep']}")
        print(f"   abstention (heldout @ tune cutoff): {report['splits']['heldout'].get('abstention_at_tune_cutoff')}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["v1", "v2"])
