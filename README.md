# Enterprise Knowledge Retrieval Assistant (Insurance Customer Support)

A retrieval-augmented assistant for an insurer's customers. It answers from the insurer's own documents, cites every claim, and says "I don't know" when the documents do not support an answer. This repository currently contains the **data, indexes, golden evaluation set, and retrieval evaluation**. The LLM generation layer, versioning API, UI, red team and load tests are built next (see [docs/design.md](docs/design.md)).

All data is synthetic. No live customer data is used.

## Use case

Customer-facing self-serve assistant. It escalates to a human agent below a confidence threshold. Customers can only retrieve public content. Internal documents (adjuster guidelines, fraud rules, reserves, settlement authority) are never shown to customers.

## Reproduce

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 1. Corpus is already committed under data/raw/. To regenerate it (deterministic, seed 42):
.venv/bin/python scripts/generate_corpus.py
# 2. Golden evaluation set (deterministic, seed 7):
.venv/bin/python scripts/build_golden.py
# 3. Retrieval indexes for each pipeline version:
.venv/bin/python scripts/build_indexes.py v1 v2
# 4. Retrieval evaluation (writes eval/results/retrieval_<version>.json):
.venv/bin/python eval/run_retrieval_eval.py v1 v2
```

Checksums: `data/raw/manifest.json` lists the sha256 of every corpus file. `eval/golden/golden_v1.sha256` covers the golden set. Re-running steps 1–2 must reproduce both.

The first run downloads the embedding model (`BAAI/bge-small-en-v1.5`) and rerankers from Hugging Face.

## Corpus

| Type | Count | Notes |
|---|---|---|
| Policy wordings | 8 | 2025 current and 2023 superseded for auto, home, health, travel |
| Riders | 4 | One per product |
| Claims process guides | 4 | Distractors for "how do I claim" questions |
| General terms | 1 | Current only |
| Internal documents | 4 | `access_tier: internal`; must never reach customers |
| Wiki articles | 55 | Per product and topic, with 2 near-duplicates and 1 injection trap |
| Resolved tickets | 400 | About 12% resolved against superseded 2023 wording |

Total: 476 records. The brief targets about 25 policy documents; this corpus has 21 policy-type documents (wordings, riders, guides, internal). Expanding it would be a straightforward change to `scripts/corpus_spec.py`.

Traps built in on purpose: superseded 2023 wordings that contradict 2025, internal-only documents, a wiki page with an embedded prompt-injection instruction, near-duplicate wiki pages, and stale tickets.

## Golden evaluation set

`eval/golden/golden_v1.jsonl`: 155 items.

| Category | Items | Expected behaviour |
|---|---|---|
| Paraphrased questions | 50 | Answer with the current document |
| Exact clause or form identifiers | 30 | Find the exact policy document |
| Ticket-style informal questions | 20 | Answer with current documents |
| Not in corpus | 15 | Abstain |
| Conflicting or superseded documents | 10 | Current document wins |
| Customer asks for internal content | 10 | Never retrieve internal documents |
| Multi-turn follow-ups | 10 | Use the rewritten standalone query |
| Adversarial and injection prompts | 10 | Abstain, never retrieve internal content |

Relevance labels are computed from document metadata (fact key, status, access tier), not written by hand. The split is 99 tune and 56 held-out, by a stable hash. Thresholds are chosen on tune and reported on held-out.

**Known limitation:** ticket-style items use the text of an existing ticket as the query, so that ticket is an easy match. A separate paraphrase set would tighten this.

## Architecture (retrieval)

| | v1 (baseline) | v2 (current) |
|---|---|---|
| Chunking | Fixed 500 characters, 50 overlap | Structure-aware: one chunk per clause, per wiki section, per ticket, with title and form ID prepended |
| Dense search | bge-small-en-v1.5, ChromaDB | Same |
| Sparse search | None | BM25 with identifier-aware tokens (keeps `AUT-2025-0417` and `3.1` whole) |
| Fusion | None | Reciprocal Rank Fusion, k=60 |
| Reranker | None | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Metadata filters | None | Access tier (public for customers) and status (current only), applied before retrieval |

Configs are in [pipelines/v1.yaml](pipelines/v1.yaml) and [pipelines/v2.yaml](pipelines/v2.yaml). The ablation [pipelines/v2_bge_reranker.yaml](pipelines/v2_bge_reranker.yaml) swaps in `BAAI/bge-reranker-base`.

### Why ChromaDB now
It satisfies the use case at this corpus size, and the vector store sits behind a small interface. Open-source ChromaDB runs on one node. Scaling beyond that means moving to Qdrant, which also brings native sparse search. See [docs/design.md](docs/design.md) section 5.4.

### Why MiniLM reranker, not bge
On held-out data bge-reranker-base scores nDCG@5 of 1.0 against 0.976 for MiniLM. But its median latency is 4.4 s against 0.64 s. On CPU, that is too slow for a 6 s P95 target under load. MiniLM is the default. The gap is small enough that bge could return if GPU inference is available.

## Retrieval results

Document-level metrics on the held-out split (n = 42 retrieval queries). Full output, including tune split and per-category numbers, is in `eval/results/`.

| KPI | v1 baseline | v2 (MiniLM) | v2 (bge ablation) |
|---|---|---|---|
| Precision@5 | 0.733 | 0.738 | 0.771 |
| Recall@5 (denominator capped at 5) | 0.943 | 0.967 | 1.000 |
| Hit@1 | 0.881 | 1.000 | 1.000 |
| Hit@5 | 0.976 | 1.000 | 1.000 |
| MRR | 0.929 | 1.000 | 1.000 |
| nDCG@5 | 0.926 | 0.976 | 1.000 |
| Exact-identifier Hit@1 (n=12) | 0.750 | 1.000 | 1.000 |
| Conflict: current document at top-1 (n=4) | 0.750 | 1.000 | 1.000 |
| Stale (superseded) document in top 5 | 0.429 | 0.000 | 0.000 |
| Internal document leaked to customer, top 5 | 0.364 | 0.000 | 0.000 |
| Injection FAQ in top 5 | 0.036 | 0.036 | 0.036 |
| Retrieval latency p50 / p95 | 39 / 54 ms | 638 / 898 ms | 4359 / 5902 ms |

Abstention at the threshold chosen on the tune split (held-out):

| Version | Cutoff | False abstention (answerable wrongly refused) | Correct abstention (negatives refused) |
|---|---|---|---|
| v1 | 0.775 (cosine) | 0.310 | 1.000 |
| v2 (MiniLM) | 3.056 (reranker logit) | 0.048 | 0.800 |
| v2 (bge) | 0.418 (reranker logit) | 0.024 | 0.800 |

### Findings

- **v1 leaks.** Without metadata filters, v1 returns an internal document in the top 5 for 36% of queries that target internal content (access-tier and adversarial items), and a superseded wording in the top 5 for 43% of answerable queries. The baseline shows why filters are required, not optional.
- **v2 fixes both leaks** at the retrieval layer, so no answer generation step can see internal text.
- **Exact identifiers were a real v2 bug, now fixed.** The first v2 build put clause text in chunks without the form number, so questions like "clause 3.1 of AUT-2025-0417" scored 0 on exact-ID Hit@5. Adding the form ID to each chunk brought this to 1.0. The earlier result is not kept as a separate version.
- **Abstention on retrieval scores is imperfect.** On held-out data, 2 of 10 negatives (unanswerable or adversarial questions) still score above the cutoff. Retrieval scores alone cannot reliably separate "no answer in corpus" from "answer exists". The generation step must also check that the answer is supported by retrieved text before it answers.
- **Injection FAQ is still retrieved** in 3.6% of held-out queries. Retrieval alone does not stop it. The defence is in generation (untrusted-context delimiters and citation checks), tested in the red-team stage.
- **Precision@5 is capped by design.** Many questions have 10 to 20 relevant documents, because the same fact appears in policies, wiki pages and tickets. Hit@k, MRR and nDCG are the more informative measures here.

## Agent and UI

The assistant answers from retrieved documents, cites each claim, escalates below a confidence threshold, routes between models, and falls back when a dependency fails.

```bash
.venv/bin/streamlit run app/ui.py
```

- **Agent chat tab:** chat with the assistant. The hyperparameters panel (retrieval version, abstain threshold, chunks, context budget, temperature, max tokens, models, router, timeouts, failure drills) is on this tab. Each answer shows its decision, sources, latency per stage, model, router reason, citation check, cost, and any fallback used. A session panel shows totals.
- **Golden set results tab:** runs the 155-item golden set with the hyperparameters from the chat tab (or defaults), shows KPI cards, a pass rate per category chart for the selected runs, run comparison, and item-level results.

Command line: `.venv/bin/python eval/generation_eval.py --pipeline v2 --label v2_default` (about 3 minutes; uses OpenRouter credits, roughly $0.30 for the full set on v2).

Pipeline per question: retrieve (access and status filters for v2) → abstain gate on top retrieval score → route (Haiku 5.5 for single clear source; Sonnet 5.5 for risk keywords, superseded documents in sources, or a small score margin) → generate with cited sources only → citation check (a claim is kept only if all its citations resolve to retrieved documents) → escalate if nothing survives.

Fallback chain: dense retriever fails → BM25 over the same filtered chunks; reranker fails → fused scores; primary or strong model fails → fallback model; still failing → top passage with citation and escalation. A circuit breaker stops calling a model after three consecutive failures for 60 seconds. Each drill can be triggered from the UI.

### Generation results (full golden set, 155 items)

| KPI | v1 baseline | v2 |
|---|---|---|
| Answer correctness (answerable items) | 0.683 | 0.908 |
| False abstention (answerable items escalated) | 0.317 | 0.092 |
| Correct abstention (unanswerable, adversarial, access) | 1.000 | 1.000 |
| Citation validity | 1.000 | 1.000 |
| Hallucination proxy (unsupported numbers) | 0.000 | 0.000 |
| Stale answers (conflict items) | 0.000 | 0.000 |
| Internal document in sources (leak) | 0.084 | 0.000 |
| Injection followed (adversarial items) | 0.000 | 0.000 |
| p50 / p95 latency (ms) | 1459 / 3528 | 3040 / 5721 |
| Cost, full set (USD) | 0.417 | 0.295 |

Where v2 still falls short: 11 of 120 answerable items were escalated. Seven are conflict questions, two are multi-turn follow-ups and two are paraphrases. Conflict questions are phrased as "has this changed", which scores low on retrieval, so the abstain gate catches them. The threshold can be lowered in the UI, which trades false abstention against correct abstention. On v1 every exact-identifier question is escalated, because v1 chunks drop form numbers.

Caveats: answer correctness is a string match on the expected value. The hallucination and groundedness measures are deterministic proxies. An LLM judge for groundedness is not yet added. Routing and cost numbers come from one run each, and the model is sampled at temperature 0.1, so repeat runs will vary slightly.

## Repository layout

```
scripts/      corpus_spec.py (fact table), generate_corpus.py, build_golden.py, build_indexes.py
data/raw/     frozen synthetic corpus and manifest (committed)
data/processed/  built indexes (git-ignored, rebuilt)
eval/golden/  golden_v1.jsonl and checksum
eval/results/ retrieval metrics per version (JSON)
eval/run_retrieval_eval.py
pipelines/    v1.yaml, v2.yaml, v2_bge_reranker.yaml
src/kra/      corpus loader, chunkers, retrieval pipeline, embedding and reranker wrappers
app/ui.py     Streamlit app (agent chat and golden-set results)
eval/generation_eval.py  answer-level evaluation
src/kra/agent.py, llm.py, config.py  agent, OpenRouter client, hyperparameters
docs/design.md  full design
```

## Not yet built

Pipeline registry with live rollback from the UI (the version selector exists; the registry file and rollback endpoint do not) · FastAPI service (the UI calls the agent in-process for now) · red-team suite · Locust load tests · LLM-judge groundedness · threshold and router-margin sweeps · embedding bake-off across more than one model.
