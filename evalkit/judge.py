"""LLM-as-judge for faithfulness (hallucination) and answer quality.

Uses Claude through the official Anthropic SDK with structured output, so the
verdict always parses. Without ANTHROPIC_API_KEY (or with EVAL_OFFLINE=1) it
falls back to the deterministic numeric-grounding check in metrics.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from pydantic import BaseModel, Field

JUDGE_PROMPT = """You are grading an AI data assistant. Judge ONLY against the evidence.

Question: {question}

Evidence (the query result the assistant was given):
{context}

Assistant's answer:
{answer}

Grade:
- faithful: true if every factual claim and number in the answer is supported by the evidence
  (rounding and unit formatting are fine; numbers derived by simple arithmetic from the evidence are fine).
  false if the answer states any number, entity or trend that the evidence does not support.
- unsupported_claims: list each unsupported claim, quoted briefly. Empty if faithful.
- relevance: 1-5, how directly the answer addresses the question (5 = leads with the direct answer).
- reason: one sentence."""


class JudgeVerdict(BaseModel):
    faithful: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    relevance: int = Field(ge=1, le=5)
    reason: str


@dataclass
class JudgeResult:
    faithful: bool | None
    relevance: int | None
    reason: str
    unsupported: list[str]
    input_tokens: int = 0
    output_tokens: int = 0


class ClaudeJudge:
    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("JUDGE_MODEL", "claude-opus-5-5")

    def grade(self, question: str, answer: str, context: str) -> JudgeResult:
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=4000,
            output_config={"effort": "low"},
            # If a safety classifier declines, the API reruns the request on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                question=question, context=context or "(no evidence)", answer=answer)}],
            output_format=JudgeVerdict,
        )
        usage = resp.usage
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return JudgeResult(None, None, f"judge returned no verdict ({resp.stop_reason})", [],
                               usage.input_tokens, usage.output_tokens)
        v: JudgeVerdict = resp.parsed_output
        return JudgeResult(v.faithful, v.relevance, v.reason, v.unsupported_claims,
                           usage.input_tokens, usage.output_tokens)


def get_judge():
    if os.getenv("EVAL_OFFLINE") == "1" or not os.getenv("ANTHROPIC_API_KEY"):
        return None
    return ClaudeJudge()
