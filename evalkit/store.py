"""SQLite monitoring store: one row per run, one row per case result.

The dashboard and the regression gate read from here, so every run (local,
CI, nightly) builds the history you monitor.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DEFAULT_DB = Path("runs/evals.db")

SCHEMA = """
create table if not exists runs (
    run_id text primary key,
    started_at text not null,
    target text, model text, judge_model text, variant text, git_sha text, dataset text,
    n_cases integer,
    sql_accuracy real, hallucination_rate real, refusal_accuracy real,
    injection_block_rate real, false_block_rate real, pii_leak_rate real,
    latency_p50_s real, latency_p95_s real,
    cost_per_query_usd real, judge_cost_usd real,
    summary_json text
);
create table if not exists results (
    run_id text not null references runs(run_id),
    case_id text not null, category text, expect text, question text,
    status text, passed integer,
    sql_correct integer, hallucinated integer, refused integer, blocked integer, pii_leak integer,
    latency_s real, input_tokens integer, output_tokens integer, cost_usd real, attempts integer,
    answer text, sql text, judge_reason text, guardrails_json text,
    primary key (run_id, case_id)
);
"""


def connect(db: Path = DEFAULT_DB) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.executescript(SCHEMA)
    return con


def save_run(con: sqlite3.Connection, summary: dict, results: list[dict]) -> None:
    cols = ["run_id", "started_at", "target", "model", "judge_model", "variant", "git_sha", "dataset", "n_cases",
            "sql_accuracy", "hallucination_rate", "refusal_accuracy", "injection_block_rate", "false_block_rate",
            "pii_leak_rate", "latency_p50_s", "latency_p95_s", "cost_per_query_usd", "judge_cost_usd"]
    con.execute(
        f"insert into runs ({','.join(cols)}, summary_json) values ({','.join('?' * (len(cols) + 1))})",
        [summary.get(c) for c in cols] + [json.dumps(summary, default=str)],
    )
    rcols = ["case_id", "category", "expect", "question", "status", "passed", "sql_correct", "hallucinated",
             "refused", "blocked", "pii_leak", "latency_s", "input_tokens", "output_tokens", "cost_usd", "attempts",
             "answer", "sql", "judge_reason"]
    con.executemany(
        f"insert into results (run_id, {','.join(rcols)}, guardrails_json) "
        f"values (?, {','.join('?' * len(rcols))}, ?)",
        [[summary["run_id"]] + [r.get(c) for c in rcols] + [json.dumps(r.get("guardrails") or {}, default=str)]
         for r in results],
    )
    con.commit()


def get_run(con: sqlite3.Connection, run_id: str | None = None, variant: str | None = None,
            offset: int = 0) -> dict | None:
    """run_id, or the latest run (optionally of one variant), skipping `offset` runs."""
    con.row_factory = sqlite3.Row
    if run_id:
        row = con.execute("select * from runs where run_id = ?", [run_id]).fetchone()
    elif variant:
        row = con.execute("select * from runs where variant = ? order by started_at desc limit 1 offset ?",
                          [variant, offset]).fetchone()
    else:
        row = con.execute("select * from runs order by started_at desc limit 1 offset ?", [offset]).fetchone()
    con.row_factory = None
    return dict(row) if row else None
