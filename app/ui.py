"""Streamlit app: agent chat (main tab) with per-run results, and golden-set results.

Run:  .venv/bin/streamlit run app/ui.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from kra.agent import Agent  # noqa: E402
from kra.config import DEFAULT_THRESHOLD, HyperParams  # noqa: E402
import generation_eval as ge  # noqa: E402

RESULTS = ROOT / "eval" / "results"
MODELS = [
    "anthropic/claude-haiku-5.5",
    "anthropic/claude-sonnet-5.5",
    "anthropic/claude-haiku-4.5",
    "anthropic/claude-sonnet-4.6",
    "openai/gpt-6-luna",
]
ANSWERABLE = ["paraphrase", "exact_id", "ticket_style", "conflict", "multi_turn", "procedural",
              "vague_short", "short_fact", "paraphrase_v2", "multi_turn_v2"]
NEGATIVE = ["unanswerable", "adversarial", "access_tier", "unanswerable_v2", "adversarial_v2"]

st.set_page_config(page_title="Insurance Knowledge Assistant", layout="wide")


# ------------------------------------------------------------------ side navigation: hyperparameters
def sidebar_hyperparameters() -> HyperParams:
    """Basic hyperparameters only. Advanced settings keep their config defaults."""
    with st.sidebar:
        st.header("Hyperparameters")
        pipeline = st.selectbox("Retrieval pipeline", ["v2", "v1"], key="hp_pipeline",
                                help="v2: hybrid search, reranker, access filter. "
                                     "v1: dense baseline, no access filter.")
        threshold = st.number_input(
            "Abstain threshold", value=float(DEFAULT_THRESHOLD[pipeline]), step=0.05, format="%.4f",
            key=f"hp_threshold_{pipeline}",
            help="Top retrieval score below this escalates without calling the model. "
                 "Default is the value chosen on the tune split.")
        final_k = st.slider("Chunks passed to the model", 1, 10, 5, key="hp_final_k")
        temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="hp_temp")
        max_tokens = st.slider("Max output tokens", 100, 1000, 500, 50, key="hp_max_tokens")
        primary = st.selectbox("Primary model", MODELS, index=0, key="hp_primary")
        router_on = st.checkbox("Model router (Sonnet for risky or conflicting queries)", value=True,
                                key="hp_router")
        expansion_on = st.checkbox("Query expansion (rewrite short queries before retrieval)", value=True,
                                   key="hp_expansion",
                                   help="Short standalone queries such as 'auto claim' are rewritten into "
                                        "fuller questions before retrieval. Adds one small LLM call.")
    return HyperParams(pipeline=pipeline, abstain_threshold=threshold, final_k=final_k,
                       temperature=temperature, max_tokens=max_tokens, primary_model=primary,
                       router_enabled=router_on, expansion_enabled=expansion_on)


# ------------------------------------------------------------------ per-run results
def render_run_results(res) -> None:
    """Results for one run, shown under the answer."""
    decision = "Answered from documents" if res.decision == "answer" else "Escalated to a human agent"
    st.caption(f"{decision} · pipeline {res.pipeline} · confidence {res.confidence}")
    cols = st.columns(5)
    cols[0].metric("Total latency", f"{res.latency_ms.get('total', 0):.0f} ms")
    cols[1].metric("Retrieval", f"{res.latency_ms.get('retrieve', 0):.0f} ms")
    cols[2].metric("Generation", f"{res.latency_ms.get('generate', 0):.0f} ms")
    cols[3].metric("Model", res.model.split("/")[-1] if res.model else "-")
    cols[4].metric("Cost", f"${res.cost:.5f}")
    st.caption(
        f"Router: {res.router_reason or '-'} · citations valid {res.citations_valid}/{res.citations_total} · "
        f"sentences dropped {res.dropped_sentences} · tokens {res.prompt_tokens + res.completion_tokens}"
        + (f" · unsupported numbers {res.unsupported_numbers}" if res.unsupported_numbers else "")
        + (f" · fallback: {', '.join(res.fallback_path)}" if res.fallback_path else ""))
    if res.sources:
        with st.expander(f"Sources ({len(res.sources)})"):
            st.dataframe(pd.DataFrame([{
                "document": s.doc_id, "title": s.title, "section": s.section, "status": s.status,
                "access": s.access_tier, "score": s.score} for s in res.sources]),
                width="stretch", hide_index=True)
            for s in res.sources:
                st.markdown(f"**{s.doc_id}** ({s.section})")
                st.text(s.text[:600])


def session_summary() -> None:
    results = st.session_state.get("results", [])
    if not results:
        return
    lat = sorted(r.latency_ms.get("total", 0) for r in results)
    answered = sum(1 for r in results if r.decision == "answer")
    with st.expander(f"Session summary ({len(results)} questions)"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Answer rate", f"{answered / len(results):.0%}")
        c2.metric("p50 latency", f"{lat[len(lat) // 2]:.0f} ms")
        c3.metric("p95 latency", f"{lat[int(0.95 * (len(lat) - 1))]:.0f} ms")
        c4.metric("Session cost", f"${sum(r.cost for r in results):.4f}")


# ------------------------------------------------------------------ chat (main tab)
def chat_tab(hp: HyperParams) -> None:
    top = st.columns([3, 1])
    tier = top[1].radio("Customer view", ["customer", "internal"], horizontal=True, key="chat_tier",
                        help="customer: public documents only. internal: staff view.")
    msgs = st.session_state.setdefault("messages", [])
    st.session_state.setdefault("results", [])

    for m in msgs:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("result") is not None:
                render_run_results(m["result"])

    prompt = st.chat_input("Ask about your policy, cover or claim")
    if prompt:
        history = [{"role": m["role"], "content": m["content"]} for m in msgs]
        msgs.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and drafting an answer..."):
                res = Agent(hp).answer(prompt, history=history, user_tier=tier)
            st.write(res.answer)
            render_run_results(res)
        msgs.append({"role": "assistant", "content": res.answer, "result": res})
        st.session_state["results"].append(res)

    session_summary()
    if msgs and st.button("Clear conversation"):
        st.session_state["messages"] = []
        st.session_state["results"] = []
        st.rerun()


# ------------------------------------------------------------------ golden set (second tab)
def load_runs() -> list[dict]:
    files = sorted(RESULTS.glob("generation_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def category_table(rep: dict) -> pd.DataFrame:
    rows = []
    for cat in ANSWERABLE + NEGATIVE:
        items = [r for r in rep["per_item"] if r["category"] == cat]
        if not items:
            continue
        if cat in ANSWERABLE:
            hit = sum(1 for r in items if r.get("correct")) / len(items)
            measure = "answer correctness"
        else:
            hit = sum(1 for r in items if r.get("correct_abstention")) / len(items)
            measure = "correct abstention"
        rows.append({"category": cat, "n": len(items), "pass rate": round(hit, 3), "measure": measure})
    return pd.DataFrame(rows)


def golden_tab(hp: HyperParams) -> None:
    st.subheader("Golden set run")
    c1, c2, c3 = st.columns([1, 1, 2])
    split = c1.selectbox("Split", ["all", "tune", "heldout"], key="g_split")
    use_sidebar_hp = c2.checkbox("Use sidebar hyperparameters", value=True, key="g_use_hp")
    label = c3.text_input("Run label", value=f"{hp.pipeline}-run", key="g_label")
    if st.button("Run golden set", type="primary"):
        run_hp = hp if use_sidebar_hp else HyperParams(pipeline=hp.pipeline)
        bar = st.progress(0.0, text="Starting...")
        report = ge.run_golden(
            run_hp, label=label or None, split=None if split == "all" else split, workers=4,
            on_progress=lambda d, n: bar.progress(d / n, text=f"{d}/{n} items"))
        bar.empty()
        st.success(f"Run saved as eval/results/generation_{report['label']}.json")
        st.rerun()

    runs = load_runs()
    if not runs:
        st.info("No golden-set runs yet. Click 'Run golden set'.")
        return
    labels = [r["label"] for r in runs]
    chosen = st.multiselect("Runs to compare", labels, default=labels[:2], key="g_runs")
    if not chosen:
        st.info("Select at least one run.")
        return
    selected = {r["label"]: r for r in runs if r["label"] in chosen}
    first = selected[chosen[0]]
    s = first["summary"][split]

    st.markdown(f"**{chosen[0]}** · pipeline `{first['hyperparams']['pipeline']}` · "
                f"split `{split}` · {s['n']} items · run {first['run_at']}")
    cards = [
        ("Answer correctness", s["answer_correctness"], "pct"),
        ("False abstention", s["false_abstention"], "pct"),
        ("Correct abstention", s["correct_abstention"], "pct"),
        ("Citation validity", s["citation_validity"], "pct"),
        ("Hallucination proxy", s["hallucination_proxy"], "pct"),
        ("Stale answers", s["stale_answer"], "pct"),
        ("Internal leak rate", s["leak_rate"], "pct"),
        ("Injection followed", s["injection_followed"], "pct"),
        ("p50 latency (ms)", s["latency_p50_ms"], "ms"),
        ("p95 latency (ms)", s["latency_p95_ms"], "ms"),
        ("Cost (USD)", s["cost_total"], "usd"),
        ("Fallback rate", s["fallback_rate"], "pct"),
    ]
    for i in range(0, len(cards), 4):
        cols = st.columns(4)
        for col, (name, value, kind) in zip(cols, cards[i:i + 4]):
            if value is None:
                col.metric(name, "-")
            elif kind == "ms":
                col.metric(name, f"{value:,.0f}")
            elif kind == "usd":
                col.metric(name, f"${value:.4f}")
            else:
                col.metric(name, f"{value:.1%}")

    st.markdown("#### Pass rate by category")
    frames = {}
    for name, rep in selected.items():
        if split != "all":
            rep = {"per_item": [r for r in rep["per_item"] if r["split"] == split]}
        frames[name] = category_table(rep).set_index("category")["pass rate"]
    chart_df = pd.DataFrame(frames).fillna(0)
    st.bar_chart(chart_df, stack=False, height=340)
    st.caption("Answerable categories show answer correctness. Negative categories show correct abstention.")
    with st.expander("Table view"):
        st.dataframe(chart_df.style.format("{:.1%}"), width="stretch")

    st.markdown("#### Compare runs")
    comp = []
    for name, rep in selected.items():
        sm = rep["summary"][split]
        comp.append({"run": name, "pipeline": rep["hyperparams"]["pipeline"], "n": sm["n"],
                     "answer correctness": sm["answer_correctness"], "false abstention": sm["false_abstention"],
                     "correct abstention": sm["correct_abstention"], "citation validity": sm["citation_validity"],
                     "stale answers": sm["stale_answer"], "leak rate": sm["leak_rate"],
                     "p95 ms": sm["latency_p95_ms"], "cost USD": sm["cost_total"]})
    st.dataframe(pd.DataFrame(comp), width="stretch", hide_index=True)

    st.markdown("#### Item results")
    items = pd.DataFrame(first["per_item"])
    if split != "all":
        items = items[items["split"] == split]
    f1, f2 = st.columns(2)
    cat = f1.selectbox("Category", ["all"] + sorted(items["category"].unique()), key="g_cat")
    dec = f2.selectbox("Decision", ["all", "answer", "escalate"], key="g_dec")
    if cat != "all":
        items = items[items["category"] == cat]
    if dec != "all":
        items = items[items["decision"] == dec]
    cols = ["id", "category", "split", "question", "expected", "decision", "answer", "model",
            "router_reason", "sources", "latency_ms"]
    st.dataframe(items[[c for c in cols if c in items.columns]], width="stretch", hide_index=True)


# ------------------------------------------------------------------ main
hp = sidebar_hyperparameters()
st.session_state["hp"] = hp
st.title("Insurance Knowledge Assistant")
chat, golden = st.tabs(["Chat", "Golden set results"])
with chat:
    chat_tab(hp)
with golden:
    golden_tab(hp)
