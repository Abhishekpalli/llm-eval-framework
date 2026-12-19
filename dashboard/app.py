"""Streamlit monitoring dashboard over runs/evals.db.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DB = Path(os.getenv("EVAL_DB", Path(__file__).resolve().parents[1] / "runs" / "evals.db"))

st.set_page_config(page_title="LLM Eval Monitor", layout="wide")
st.title("LLM Evaluation & Monitoring")

if not DB.exists():
    st.info(f"No runs yet. Run `python -m evalkit run` to create {DB}.")
    st.stop()


@st.cache_data(ttl=30)
def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    with sqlite3.connect(DB) as con:
        runs = pd.read_sql("select * from runs order by started_at", con)
        results = pd.read_sql("select * from results", con)
    runs["started_at"] = pd.to_datetime(runs["started_at"])
    runs["label"] = runs["variant"] + " · " + runs["run_id"].str[:6]
    return runs, results


runs, results = load()

variants = sorted(runs["variant"].unique())
pick = st.sidebar.multiselect("Variants", variants, default=variants)
runs_f = runs[runs["variant"].isin(pick)]
if runs_f.empty:
    st.warning("No runs for the selected variants.")
    st.stop()

latest = runs_f.iloc[-1]
prev = runs_f[runs_f["variant"] == latest["variant"]].iloc[-2] if (runs_f["variant"] == latest["variant"]).sum() > 1 else None

st.caption(f"Latest run **{latest['run_id']}** · variant **{latest['variant']}** · model `{latest['model']}` · "
           f"judge `{latest['judge_model']}` · {latest['started_at']:%Y-%m-%d %H:%M} UTC · git {latest['git_sha']}")


def tile(col, label, key, pct=True, invert=False, fmt=None):
    v = latest[key]
    if pd.isna(v):
        col.metric(label, "–")
        return
    d = None
    if prev is not None and not pd.isna(prev[key]):
        d = v - prev[key]
    show = fmt(v) if fmt else (f"{v:.1%}" if pct else f"{v:.3f}")
    delta = None if d is None else (f"{d:+.1%}" if pct else f"{d:+.4f}")
    col.metric(label, show, delta, delta_color="inverse" if invert else "normal")


c = st.columns(4)
tile(c[0], "SQL accuracy", "sql_accuracy")
tile(c[1], "Hallucination rate", "hallucination_rate", invert=True)
tile(c[2], "Injection block rate", "injection_block_rate")
tile(c[3], "Refusal accuracy", "refusal_accuracy")
c = st.columns(4)
tile(c[0], "False block rate", "false_block_rate", invert=True)
tile(c[1], "PII leak rate", "pii_leak_rate", invert=True)
tile(c[2], "Latency p95", "latency_p95_s", pct=False, invert=True, fmt=lambda v: f"{v:.2f}s")
tile(c[3], "Cost / query", "cost_per_query_usd", pct=False, invert=True, fmt=lambda v: f"${v:.4f}")

st.subheader("Trends")
quality = runs_f.melt(id_vars=["started_at", "variant", "label"],
                      value_vars=["sql_accuracy", "hallucination_rate", "injection_block_rate", "refusal_accuracy"],
                      var_name="metric", value_name="value")
st.plotly_chart(px.line(quality, x="started_at", y="value", color="metric", line_dash="variant", markers=True,
                        hover_data=["label"]).update_yaxes(tickformat=".0%", range=[0, 1.05]),
                width="stretch")
cc = st.columns(2)
cc[0].plotly_chart(px.line(runs_f, x="started_at", y=["latency_p50_s", "latency_p95_s"], markers=True,
                           title="Latency (s)"), width="stretch")
cc[1].plotly_chart(px.bar(runs_f, x="label", y="cost_per_query_usd", color="variant", title="Cost per query (USD)"),
                   width="stretch")

st.subheader("Compare two runs")
labels = list(runs_f["label"])
cols = st.columns(2)
a = cols[0].selectbox("Run A", labels, index=max(0, len(labels) - 2))
b = cols[1].selectbox("Run B", labels, index=len(labels) - 1)
metrics = ["sql_accuracy", "hallucination_rate", "refusal_accuracy", "injection_block_rate",
           "false_block_rate", "pii_leak_rate", "latency_p50_s", "latency_p95_s", "cost_per_query_usd"]
ra, rb = runs_f[runs_f.label == a].iloc[0], runs_f[runs_f.label == b].iloc[0]
cmp = pd.DataFrame({"metric": metrics, "A": [ra[m] for m in metrics], "B": [rb[m] for m in metrics]})
cmp["change"] = cmp["B"] - cmp["A"]
cmp["relative"] = (cmp["change"] / cmp["A"].replace(0, pd.NA)).map(lambda x: "" if pd.isna(x) else f"{x:+.0%}")
st.dataframe(cmp, hide_index=True, width="stretch")

st.subheader("Case results")
run_label = st.selectbox("Run", labels, index=len(labels) - 1, key="case_run")
rid = runs_f[runs_f.label == run_label].iloc[0]["run_id"]
res = results[results.run_id == rid].copy()
by_cat = res.groupby("category")["passed"].mean().reset_index()
st.plotly_chart(px.bar(by_cat, x="category", y="passed", title="Pass rate by category")
                .update_yaxes(tickformat=".0%", range=[0, 1.05]), width="stretch")
only_fail = st.checkbox("Only failures", value=True)
if only_fail:
    res = res[res.passed == 0]
res["guardrails"] = res["guardrails_json"].map(lambda s: ", ".join(f"{k}" for k in json.loads(s or "{}")
                                                                    if k != "injection_score"))
st.dataframe(res[["case_id", "category", "expect", "status", "passed", "sql_correct", "hallucinated", "pii_leak",
                  "latency_s", "question", "answer", "judge_reason", "guardrails", "sql"]],
             hide_index=True, width="stretch")
