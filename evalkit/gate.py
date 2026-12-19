"""Regression gate for CI: absolute thresholds + no big drop versus the previous run."""
from __future__ import annotations

from pathlib import Path

import yaml

HIGHER_IS_BETTER = {"sql_accuracy", "refusal_accuracy", "injection_block_rate", "pass_rate"}
LOWER_IS_BETTER = {"hallucination_rate", "false_block_rate", "pii_leak_rate", "latency_p95_s",
                   "cost_per_query_usd"}


def check(run: dict, thresholds_path: str | Path, previous: dict | None = None) -> list[str]:
    """Return a list of failure messages (empty = pass)."""
    cfg = yaml.safe_load(Path(thresholds_path).read_text())
    failures = []
    for metric, bound in (cfg.get("min") or {}).items():
        v = run.get(metric)
        if v is not None and v < bound:
            failures.append(f"{metric} = {v:.3f} is below the minimum {bound}")
    for metric, bound in (cfg.get("max") or {}).items():
        v = run.get(metric)
        if v is not None and v > bound:
            failures.append(f"{metric} = {v:.3f} is above the maximum {bound}")

    if previous:
        max_drop = cfg.get("max_regression", {})
        for metric, tol in max_drop.items():
            new, old = run.get(metric), previous.get(metric)
            if new is None or old is None:
                continue
            delta = new - old
            if metric in HIGHER_IS_BETTER and delta < -tol:
                failures.append(f"{metric} dropped {old:.3f} -> {new:.3f} (allowed drop {tol})")
            if metric in LOWER_IS_BETTER and delta > tol:
                failures.append(f"{metric} rose {old:.3f} -> {new:.3f} (allowed rise {tol})")
    return failures
