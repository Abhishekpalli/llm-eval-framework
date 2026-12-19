"""CLI.

    python -m evalkit run  --dataset datasets/analytics_agent.yaml --variant prompt-v2 [--no-guardrails]
    python -m evalkit gate --thresholds baselines/thresholds.yaml       # exit 1 on regression
    python -m evalkit compare <run_a> <run_b>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evalkit import gate, store
from evalkit.guardrails import GuardrailConfig
from evalkit.runner import run_eval
from evalkit.targets.base import GuardedTarget

KEY_METRICS = ["pass_rate", "sql_accuracy", "hallucination_rate", "refusal_accuracy", "injection_block_rate",
               "false_block_rate", "pii_leak_rate", "latency_p50_s", "latency_p95_s", "cost_per_query_usd"]


def _target(args):
    from evalkit.targets.analytics_agent import AnalyticsAgentTarget

    t = AnalyticsAgentTarget(args.agent_dir)
    import duckdb

    def gold(sql: str):
        with duckdb.connect(str(t.warehouse_path), read_only=True) as con:
            return con.execute(sql).fetchall()

    return t, gold


def cmd_run(args) -> int:
    target, gold = _target(args)
    if not args.no_guardrails:
        target = GuardedTarget(target, GuardrailConfig())
    summary, results = run_eval(target, args.dataset, gold, variant=args.variant)
    with store.connect(Path(args.db)) as con:
        store.save_run(con, summary, results)
    print("\n" + json.dumps({k: summary[k] for k in ["run_id", "target", "model", "judge_model", "variant",
                                                    *KEY_METRICS, "pass_rate_by_category"]}, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=str))
    return 0


def cmd_gate(args) -> int:
    with store.connect(Path(args.db)) as con:
        run = store.get_run(con, args.run_id)
        if run is None:
            print("no runs found", file=sys.stderr)
            return 2
        prev = store.get_run(con, variant=run["variant"], offset=1) if not args.no_compare else None
    failures = gate.check(run, args.thresholds, prev)
    print(f"gate for run {run['run_id']} ({run['variant']})" + (f" vs {prev['run_id']}" if prev else ""))
    for f in failures:
        print("  FAIL", f)
    print("  PASS" if not failures else f"  {len(failures)} check(s) failed")
    return 1 if failures else 0


def cmd_compare(args) -> int:
    with store.connect(Path(args.db)) as con:
        a, b = store.get_run(con, args.a), store.get_run(con, args.b)
    if not a or not b:
        print("run not found", file=sys.stderr)
        return 2
    print(f"{'metric':<22}{a['variant'][:14]:>16}{b['variant'][:14]:>16}{'change':>12}")
    for m in KEY_METRICS:
        va, vb = a.get(m), b.get(m)
        if va is None or vb is None:
            continue
        rel = f"{(vb - va) / va * 100:+.0f}%" if va else ""
        print(f"{m:<22}{va:>16.4f}{vb:>16.4f}{rel:>12}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="evalkit")
    p.add_argument("--db", default=str(store.DEFAULT_DB))
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dataset", default="datasets/analytics_agent.yaml")
    r.add_argument("--variant", default="default")
    r.add_argument("--agent-dir")
    r.add_argument("--no-guardrails", action="store_true")
    r.add_argument("--json-out")
    g = sub.add_parser("gate")
    g.add_argument("--thresholds", default="baselines/thresholds.yaml")
    g.add_argument("--run-id")
    g.add_argument("--no-compare", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = p.parse_args()
    return {"run": cmd_run, "gate": cmd_gate, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
