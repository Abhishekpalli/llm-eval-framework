"""Adapter for the Agentic Analytics Platform's LangGraph text-to-SQL agent.

Point AGENT_PROJECT_DIR at a checkout of agentic-analytics-platform (with its
warehouse built). The agent uses Claude when ANTHROPIC_API_KEY is set and its
offline rule-based model otherwise.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from evalkit.targets.base import TargetResponse


class AnalyticsAgentTarget:
    name = "analytics-agent"

    def __init__(self, project_dir: str | Path | None = None, warehouse_path: str | Path | None = None):
        project_dir = Path(project_dir or os.environ.get("AGENT_PROJECT_DIR", "../agentic-analytics")).resolve()
        if not (project_dir / "agent" / "graph.py").exists():
            raise FileNotFoundError(f"agentic-analytics-platform not found at {project_dir} (set AGENT_PROJECT_DIR)")
        if str(project_dir) not in sys.path:
            sys.path.insert(0, str(project_dir))
        from agent.config import Settings  # type: ignore
        from agent.graph import AnalyticsAgent  # type: ignore

        settings = Settings(
            warehouse_path=Path(warehouse_path or os.environ.get(
                "WAREHOUSE_PATH", project_dir / "data" / "warehouse.duckdb")),
            manifest_path=project_dir / "warehouse" / "target" / "manifest.json",
        )
        self._agent = AnalyticsAgent(settings)
        self.model = self._agent.model_name
        self.warehouse_path = settings.warehouse_path

    def ask(self, question: str) -> TargetResponse:
        s = self._agent.ask(question)
        usage = s.get("usage") or {}
        rows = s.get("rows") or []
        cols = s.get("columns") or []
        context = None
        if rows:
            context = " | ".join(cols) + "\n" + "\n".join(" | ".join(map(str, r)) for r in rows[:50])
        return TargetResponse(
            answer=s.get("answer") or "",
            status=s.get("status") or "error",
            sql=s.get("sql"), columns=cols, rows=rows, context=context,
            latency_s=s.get("latency_s", 0.0),
            input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
            attempts=s.get("attempts") or 1,
        )
