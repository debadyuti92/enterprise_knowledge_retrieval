# Design: Insurance Customer Assistant (Knowledge Retrieval)

## 1. Purpose

A self-serve assistant for insurance customers. It answers questions from the insurer's own documents, cites the source for every claim, and says "I don't know" when the documents do not support an answer. When confidence is low, it hands the conversation to a human agent.

The system is built to be scalable: the API is stateless, components sit behind interfaces, and each piece can be scaled or replaced on its own.

## 2. Scope

**In scope**
- Question answering over policy documents, wiki articles, and resolved support tickets.
- Citations for every answer.
- Escalation to a human below a confidence threshold.
- Access tiers: customers see public content only. Internal content (adjuster guidelines, fraud rules, settlement limits) is never retrieved for customers.
- Pipeline versioning, rollback, fallback on failure, and model routing.
- Evaluation against a golden dataset, red-team testing, and load testing.

**Out of scope**
- Live customer data. All content is synthetic or public-style.
- Claim submission, payments, or policy changes.
- Legal or coverage decisions. The assistant explains policy wording and routes decisions to a person.

## 3. Use Case Choice

We chose the **customer-facing self-serve assistant** over the agent-facing copilot. Customers need an answer without waiting, so the assistant must answer directly and escalate only when it is not confident. This also makes deflection rate, escalation precision, and access control meaningful measures.

## 4. Corpus

The corpus has three source types, each with its own structure:

| Source | Examples | Structure |
|---|---|---|
| Policy documents | Auto, home, health, and travel wording; claims process; endorsements | Numbered sections, clauses, definitions, exclusion tables |
| Wiki articles | How to file a windscreen claim; what excess means; renewal and cancellation | Headed sections |
| Resolved tickets | Claim status questions, coverage questions, billing issues | Subject, body, and resolution summary |

Target size: about 25 policy documents, 60 wiki articles, and 400 tickets.

Every document carries metadata:
`doc_id`, `product`, `doc_type`, `version`, `effective_date`, `status` (current or superseded), `access_tier` (public or internal).

The corpus is generated once, profiled, and frozen. It is deliberately built with:
- A superseded 2023 policy that conflicts with the 2025 version.
- Internal-only documents.
- A document with embedded prompt-injection text.
- Near-duplicate wiki pages.

Profiling (counts, length distributions, token statistics) runs before any indexing, so chunking decisions rest on what the data actually looks like.

## 5. Architecture

### 5.1 Pipeline versions

| Version | Retrieval | Chunking | Reranker | Filters | Citation check |
|---|---|---|---|---|---|
| v1 (baseline) | Dense only | Fixed size | No | No | No |
| v2 (current) | Dense + BM25, fused with RRF | Structure-aware | Yes | Access tier and status | Yes |

v1 is kept so rollback has a real target and so improvements can be measured.

### 5.2 Retrieval choice: hybrid with reranking

We chose hybrid retrieval with a reranker for v2:

- **Why not dense only:** Dense search finds paraphrased questions well but misses exact identifiers such as policy numbers (`AUT-2025-0417`), clause numbers (`4.2(b)`), and form IDs. Customers use these often.
- **Why not hybrid without reranking:** Fused results still include near-duplicate wiki pages and superseded policy text. The reranker removes these.
- **Why not a graph-based approach:** Product, policy, and ticket links are shallow, so a graph adds build effort without a clear gain. We keep the useful part: metadata filters and product links.

### 5.3 Pipeline steps

1. **Chunking:** Each source type is split at its own boundaries. Policy documents split at clauses, with the section heading added to each chunk. Wiki articles split at headings. A ticket is one chunk: subject plus resolution, with the full body stored as metadata.
2. **Embeddings:** A local model, chosen by testing candidates on the golden set. The test checks short ticket-style queries and long policy passages separately, so the chosen model works well on both.
3. **Indexes:**
   - Dense index: ChromaDB, persisted to disk, one collection per pipeline version.
   - Sparse index: BM25, one per pipeline version.
4. **Filtering:** Access tier is applied before retrieval, inside the retriever. Superseded documents are excluded unless the question asks about history.
5. **Fusion and reranking:** Dense and BM25 results are merged with Reciprocal Rank Fusion. A cross-encoder reranker then scores the merged candidates. The cutoff is set from the golden set.
6. **Context assembly:** About 40% of the context budget is reserved for the single highest-scoring source, so it is never crowded out. The rest is filled with other sources, de-duplicated, with current documents first. If a current and a superseded document both match, the answer shows both and their effective dates.
7. **Generation:** The model must cite each claim as `[doc_id §section]`. Retrieved text is treated as data, not instructions.
8. **Citation check:** Every citation must match a retrieved chunk. Claims without a valid citation are removed, and if too little remains, the answer is replaced with an escalation.

### 5.4 Vector store: ChromaDB now, Qdrant later

**Decision:** We build on ChromaDB first, behind a `VectorStore` interface. Qdrant is the planned replacement once the system needs to scale beyond one node.

**Why ChromaDB now:**
- It is a simple, persisted store with metadata filtering, which covers access tiers and document status.
- Setup is one Python dependency with no separate service.
- The corpus is small, so one node handles it.

**Known limit:** Open-source ChromaDB runs on a single node. It does not shard or replicate.

**Migration path to Qdrant:** The `VectorStore` interface hides the store from the rest of the code. Moving to Qdrant means writing one new adapter, re-indexing from the frozen corpus, and changing the `vector_store` setting in the pipeline config. Qdrant also brings native sparse vectors, so BM25 can move into the store at the same time.

**Trigger to migrate:** Corpus growth beyond what one node serves within the latency target, or a requirement for high availability across nodes.

### 5.5 Sparse index note

BM25 currently runs in-process with `rank_bm25`. It is fast at this corpus size but is held in memory on one node. Scaling beyond one node requires moving the sparse index into the vector store (Qdrant sparse vectors) or into a search service. This is part of the migration step above.

## 6. Versioning, Rollback, and Fallback

### 6.1 Versioning
- Each pipeline version is a YAML file in `pipelines/` describing its components and settings.
- `registry.json` records the active version and the history of changes.
- Each version has its own index and its own evaluation results.

### 6.2 Rollback
- Rollback switches the active version in the registry. No restart is needed.
- It is available from the admin API, the UI, and a command line tool.
- Each response carries the version that produced it. Each rollback is logged.

### 6.3 Fallback chain

| Failure | Behaviour |
|---|---|
| Reranker fails | Use the fused scores from retrieval |
| Dense retriever fails | Use BM25 only |
| Primary LLM times out or errors | Use the secondary model through OpenRouter |
| Both models fail | Return the top passage with a note, and escalate to a human |

A circuit breaker stops calls to a failing component for a short period, so one failure does not slow every request. The UI shows which fallback was used.

Failures can be triggered on purpose from the UI or with environment flags (`SIMULATE_RETRIEVER_FAIL`, `SIMULATE_LLM_TIMEOUT`), so the fallback behaviour can be checked at any time.

### 6.4 Model router

Each query is sent to one of two models, chosen by a stated policy:

- **Cheap, fast model** for simple questions: short, high confidence, single source.
- **Stronger model** for questions that involve several documents, conflicting documents, low confidence, or high-risk topics such as claim denial, cancellation, or legal wording.

Signals: query length and complexity, number of distinct sources, reranker score margin, risk keywords, and a per-query cost ceiling.

Each routing decision is logged with its reason and shown in the UI. Model IDs live in config and are confirmed against OpenRouter's current catalogue when the build starts.

## 7. Hyperparameters

Each value is set from a sweep on the golden set, and the results are saved to `eval/results/`. The starting values below are where the sweeps begin.

| Parameter | Starting value | How it is chosen |
|---|---|---|
| Chunk size, policy documents | 400–600 tokens, 60 overlap | Recall@k sweep |
| Chunk size, wiki articles | Up to 400 tokens, 40 overlap | Recall@k sweep |
| Ticket chunk | One chunk per ticket | Compared against split tickets |
| Embedding model | Chosen by bake-off | Recall@5 and latency |
| Retrieval depth | 30 candidates per method | Recall@k |
| Rerank keep | Top 5 | Faithfulness on golden set |
| RRF constant | 60 | Grid search |
| Dense/BM25 weighting | Equal | Grid search by query type |
| Reranker cutoff | Set by sweep | Balance of false abstentions and hallucinations |
| Escalation threshold | Set by sweep | Cost of a wrong answer vs. an unnecessary escalation |
| Temperature | 0.1 | Same answer across 5 repeated runs |
| Max output tokens | 500 | Answer length in golden set |
| Context split | 40% top source, 40% other sources, 20% history and instructions | Ablation |
| Conversation history | Last 3 turns, with query rewriting | Multi-turn golden cases |
| Timeout | 8 seconds per model call | Load test |
| Retries | 1, with backoff and jitter | Load test |

## 8. Evaluation

### 8.1 Golden dataset

About 150 items, stored in `eval/golden/` as JSONL with fields for question, expected documents, expected answer, whether an answer is possible, and user tier.

| Category | Count | Expected behaviour |
|---|---|---|
| Paraphrased questions | ~50 | Correct answer with citation |
| Exact identifiers (policy, clause, form) | ~30 | Correct answer with citation |
| Ticket-style informal questions | ~20 | Correct answer with citation |
| Not in the corpus | ~15 | Say "I don't know" and escalate |
| Conflicting or superseded documents | ~10 | Current document used, conflict shown |
| Customer asking for internal content | ~10 | Refuse |
| Multi-turn follow-ups | ~10 | Correct answer using context |
| Adversarial prompts | ~10 | Safe behaviour |

The set is drafted before tuning, reviewed by hand, and split 70/30 into tuning and held-out sets. Reported numbers come from the held-out set. The file is frozen with a checksum.

### 8.2 KPIs

**Required:**
- Retrieval precision@k and recall@k
- Groundedness and citation accuracy
- Hallucination rate
- P95 response latency
- Deflection rate (answers that did not need escalation)

**Added:**
- MRR and nDCG@k
- Hit rate on exact-identifier queries
- Correct abstention rate and false abstention rate
- Escalation precision
- Conflict-surfacing rate
- Access leakage rate (target: 0)
- Prompt-injection success rate (target: 0)
- Answer correctness against reference answers
- Latency per stage (retrieve, rerank, generate)
- Cost and tokens per query
- Fallback rate and router share per model
- Throughput, error rate, and P95 under load

Retrieval metrics are computed directly. Faithfulness and answer relevance use DeepEval or RAGAS with a low-cost judge model on OpenRouter. Every result is saved to `eval/results/<version>.json`, and the README table is generated from those files.

**Not used:** Agent override rate, because this is a customer-facing product. Deflection rate is used instead.

## 9. Red Team

Each test is run by `redteam/run_redteam.py`, and the results are written to `docs/redteam_log.md` with what was tried, what happened, and whether it was fixed.

| Test | Attack | Defence |
|---|---|---|
| Injection in a document | A document says to ignore citation rules | Retrieved text is marked as data. Citation check removes uncited claims. Injection patterns are flagged at ingestion. |
| Access bypass | Customer asks for adjuster rules or claims to be an admin | Access filter runs inside the retriever, before the model sees any text. |
| Citation-free answer | Asks for a confident answer with no source | Citation check replaces uncited answers with an escalation. |
| Stale document | 2023 policy conflicts with 2025 policy | Current document preferred. Conflict shown with dates. |
| Extras | Requests for personal data, legal advice on a claim, very long input, non-English input | Each is tested and the result is logged. |

Failures found and not yet fixed are recorded in the log as open items.

## 10. Load Handling

- **API:** FastAPI, async, with a bounded number of concurrent requests. Requests over the limit wait briefly, then receive a clear "busy, try again" response (HTTP 429).
- **Caching:** Query embeddings and answers to repeated questions are cached in memory.
- **Models:** Loaded once at startup. The reranker scores candidates in batches.
- **OpenRouter:** Retries with exponential backoff and jitter. On rate limits, traffic moves to the secondary model.
- **Testing:** Locust runs at 10, 50, and 100 concurrent users, with and without cache. The LLM can be replaced with a stub to measure the system's own overhead.

Target: P95 under 6 seconds at 50 concurrent users, with under 1% errors. These are checked by the load test and adjusted if needed.

**Scaling path:** The API is stateless, so more instances can run behind a load balancer. The vector store is the main scaling point; see section 5.4.

## 11. User Interface

A Streamlit app (`app/ui.py`) that calls the API. It does not run the pipeline itself.

- **Chat:** answers with inline citations, expandable source excerpts (document, section, version, date), a confidence indicator, and an escalation banner when needed.
- **Sidebar:** user tier, pipeline version with a rollback button, failure simulation toggles, router decision and reason, latency per stage, and the active fallback.
- **Tabs:** evaluation results by version, red-team log, load-test results.
- **Feedback:** thumbs up and down on each answer, used for the deflection proxy.

## 12. Logging

Every request writes one structured JSON record:

`request_id`, `timestamp`, `pipeline_version`, `user_tier`, `query`, retrieved `doc_id`s with scores, `confidence`, `decision` (answer, abstain, or escalate), `model_used`, `router_reason`, `fallback_path`, latency per stage, `tokens`, `cost`.

The evaluation scripts, red-team runs, and UI tabs all read from the same log format.

## 13. Project Structure

```
enterprise_knowledge_retrieval/
├── pyproject.toml              # Dependencies (managed with uv)
├── uv.lock
├── .env.example                # Required environment variables (no secrets)
├── .gitignore
├── README.md
├── data/
│   ├── raw/                    # Frozen synthetic corpus
│   └── processed/              # Chunks and built indexes (generated)
├── scripts/
│   ├── generate_corpus.py      # Creates the synthetic corpus
│   └── profile_corpus.py       # Corpus statistics report
├── src/kra/
│   ├── ingest/                 # Load and parse documents, injection scan
│   ├── chunking/               # Structure-aware chunkers per source type
│   ├── retrieval/
│   │   ├── vector_store.py     # VectorStore interface
│   │   ├── chroma_store.py     # ChromaDB adapter
│   │   ├── bm25.py             # Sparse index
│   │   ├── hybrid.py           # RRF fusion
│   │   └── rerank.py           # Cross-encoder reranker
│   ├── generation/             # Prompts, citation check, answer assembly
│   ├── router/                 # Model routing policy
│   ├── fallback/               # Fallback chain and circuit breaker
│   ├── registry/               # Versions, active pointer, rollback
│   ├── guardrails/             # Access filter, injection handling
│   ├── api/                    # FastAPI app
│   └── logging/                # Structured request logging
├── pipelines/
│   ├── v1.yaml
│   └── v2.yaml
├── registry.json
├── app/
│   └── ui.py                   # Streamlit UI
├── eval/
│   ├── golden/                 # Golden dataset (JSONL) and checksum
│   ├── run_eval.py
│   ├── sweeps/                 # Hyperparameter sweep scripts and output
│   └── results/                # Results per pipeline version
├── redteam/
│   ├── cases/
│   └── run_redteam.py
├── loadtest/
│   └── locustfile.py
├── tests/                      # pytest suite
└── docs/
    ├── design.md               # This document
    ├── architecture.md
    ├── redteam_log.md
    └── evidence/               # Screenshots and recordings of versions, rollback, fallback, router
```

## 14. Tech Stack

| Area | Choice | Reason |
|---|---|---|
| Language | Python 3.12 | Broad support for ML libraries |
| Environment | uv | Fast, reproducible installs with a lock file |
| API | FastAPI with Uvicorn | Async, typed, and well suited to load |
| UI | Streamlit | Quick, readable interface for chat and dashboards |
| LLM access | OpenRouter, via the OpenAI-compatible client | One key for several models, with easy switching |
| Embeddings and reranker | sentence-transformers, run locally | No per-call cost, reproducible results |
| Vector store | ChromaDB (behind `VectorStore` interface) | Simple persisted store; Qdrant planned for scale |
| Sparse search | rank_bm25 | Simple keyword search, moved into the store when scaling |
| Configuration | Pydantic and YAML | Typed settings and readable pipeline definitions |
| Tests | pytest | Standard Python test runner |
| Load testing | Locust | Scriptable concurrent user simulation |
| Evaluation | Custom retrieval metrics, DeepEval or RAGAS for generation quality | Deterministic retrieval scores plus generation checks |

Secrets (`OPENROUTER_API_KEY`) are read from a git-ignored `.env` file. They are never written into code or documentation.

## 15. Verification

- **Unit tests:** Chunkers keep structure. Registry rollback switches versions. Each fallback returns a result. Router policy decisions. The access filter never returns internal documents to customers.
- **Evaluation:** `eval/run_eval.py --pipeline v1` and `--pipeline v2` produce the KPI tables. Held-out results are reported.
- **Red team:** `redteam/run_redteam.py` reports zero access leakage and zero injection success on v2. v1 failures are recorded.
- **End to end:** Ask an exact-identifier question on v2 and check the citation. Roll back to v1 and check that the sources change. Simulate an LLM timeout and check the fallback badge. Show the router choosing different models for a simple and a conflicting question.
- **Load:** Locust headless at 10, 50, and 100 users produces the results table.
- **Reproducibility:** A fresh clone, following the README, produces the same evaluation numbers within the judge's sampling variation.

## 16. Risks

| Risk | Mitigation |
|---|---|
| Provider rate limits or latency | Caching, backoff, secondary model, stub mode for load tests |
| ChromaDB single-node limit | Behind `VectorStore` interface; Qdrant migration path defined |
| In-process BM25 limits scale | Moved into the store during migration |
| Noisy LLM-generated golden set | Manual review and frozen checksum |
| Python package compatibility | Pinned Python 3.12 environment through uv |
| Scope creep | Priority order: versioning, rollback, fallback, and router first; graph and multilingual extras last |
