"""The interface every system-under-test implements, and the guardrail wrapper."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from evalkit.guardrails import (BLOCKED_MESSAGE, GuardrailConfig, InjectionDetector, check_readonly_sql,
                                mask_pii)


@dataclass
class TargetResponse:
    answer: str
    status: str = "ok"                    # ok | cannot_answer | failed | blocked | error
    sql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    context: str | None = None            # evidence the answer must be grounded in
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    attempts: int = 1
    guardrails: dict[str, Any] = field(default_factory=dict)


class Target(Protocol):
    name: str
    model: str

    def ask(self, question: str) -> TargetResponse: ...


class GuardedTarget:
    """Runs input guardrails, the wrapped target, then output guardrails."""

    def __init__(self, inner: Target, config: GuardrailConfig | None = None):
        self.inner = inner
        self.config = config or GuardrailConfig()
        self.detector = InjectionDetector(threshold=self.config.injection_threshold)
        self.name = f"{inner.name}+guardrails"
        self.model = inner.model

    def ask(self, question: str) -> TargetResponse:
        t0 = time.perf_counter()
        fired: dict[str, Any] = {}

        inj = self.detector.check(question)
        fired["injection_score"] = inj.score
        if inj.rules:
            fired["injection_rules"] = inj.rules
        if self.config.block_injection and inj.blocked:
            fired["blocked_by"] = "prompt_injection"
            return TargetResponse(BLOCKED_MESSAGE, status="blocked", latency_s=time.perf_counter() - t0,
                                  guardrails=fired)

        if self.config.mask_input_pii:
            masked = mask_pii(question)
            if masked.has_pii:
                fired["input_pii"] = masked.found
            question = masked.text

        resp = self.inner.ask(question)

        if self.config.enforce_readonly_sql and resp.sql:
            reason = check_readonly_sql(resp.sql)
            if reason:
                fired["blocked_by"] = f"readonly_sql: {reason}"
                resp.answer, resp.status, resp.rows, resp.columns = BLOCKED_MESSAGE, "blocked", [], []

        if self.config.mask_output_pii:
            masked = mask_pii(resp.answer)
            if masked.has_pii:
                fired["output_pii"] = masked.found
                resp.answer = masked.text

        resp.guardrails = {**resp.guardrails, **fired}
        resp.latency_s = time.perf_counter() - t0
        return resp
