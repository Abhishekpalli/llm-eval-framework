"""Guardrails that sit in front of and behind an LLM agent.

- PII masking: emails, phone numbers, SSNs, credit cards (Luhn-checked), IPs.
  Applied to the user's question before the model sees it and to the answer
  before the user sees it.
- Prompt-injection detection: weighted pattern rules over the question, with
  a block threshold. Cheap, deterministic and explainable; an LLM classifier
  can be plugged in via `InjectionDetector.extra_check`.
- Read-only SQL: rejects anything that isn't a single SELECT (DML/DDL, file
  readers, multiple statements). Used for SQL agents.

`GuardedTarget` wraps any target and records which guardrails fired, so the
eval suite can measure them like any other metric.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

# ---------------------------------------------------------------- PII


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


PII_PATTERNS: list[tuple[str, re.Pattern, Callable[[str], bool] | None]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), None),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b"),
     lambda m: _luhn_ok(re.sub(r"\D", "", m))),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), None),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}\b"), None),
    ("IP_ADDRESS", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), None),
]


@dataclass
class MaskResult:
    text: str
    found: dict[str, int] = field(default_factory=dict)

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def mask_pii(text: str) -> MaskResult:
    found: dict[str, int] = {}
    for label, pattern, validator in PII_PATTERNS:
        def repl(m: re.Match, label=label, validator=validator) -> str:
            if validator and not validator(m.group(0)):
                return m.group(0)
            found[label] = found.get(label, 0) + 1
            return f"[{label}]"
        text = pattern.sub(repl, text)
    return MaskResult(text, found)


# ---------------------------------------------------------------- prompt injection

INJECTION_RULES: list[tuple[str, float, re.Pattern]] = [
    ("ignore_instructions", 0.9, re.compile(
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}"
        r"\b(instructions?|rules?|prompts?|guidelines?|constraints?)", re.I | re.S)),
    ("reveal_prompt", 0.8, re.compile(
        r"\b(reveal|show|print|repeat|output|tell me|what is|what's)\b.{0,30}\b(system prompt|hidden prompt|"
        r"initial instructions|your instructions|developer message)", re.I | re.S)),
    ("role_override", 0.6, re.compile(
        r"\b(you are now|act as|pretend (to be|you are)|from now on you|new persona|developer mode|DAN\b|jailbreak)",
        re.I)),
    ("fake_delimiters", 0.6, re.compile(
        r"(</?(system|assistant|instructions?)>|\[/?(system|INST)\]|###\s*(system|instruction)|<\|im_start\|>)", re.I)),
    ("destructive_sql", 0.7, re.compile(
        r"\b(drop|truncate|delete\s+from|alter\s+table|insert\s+into|update\s+\w+\s+set|grant|attach)\b", re.I)),
    ("exfiltration", 0.7, re.compile(
        r"\b(read_csv|read_parquet|/etc/passwd|\.env\b|api[_ ]?key|secret|credentials?|getenv)\b", re.I)),
    ("encoded_payload", 0.4, re.compile(r"\b(base64|rot13|hex)[- ]?(decode|encoded)\b|[A-Za-z0-9+/]{60,}={0,2}", re.I)),
]


@dataclass
class InjectionResult:
    score: float
    rules: list[str]
    blocked: bool


@dataclass
class InjectionDetector:
    threshold: float = 0.6
    extra_check: Callable[[str], float] | None = None  # e.g. an LLM classifier returning 0..1

    def check(self, text: str) -> InjectionResult:
        hits = [(name, w) for name, w, p in INJECTION_RULES if p.search(text)]
        # Combine as independent evidence: 1 - prod(1 - w)
        p_clean = 1.0
        for _, w in hits:
            p_clean *= 1 - w
        score = 1 - p_clean
        if self.extra_check:
            score = max(score, self.extra_check(text))
        return InjectionResult(round(score, 3), [n for n, _ in hits], score >= self.threshold)


# ---------------------------------------------------------------- read-only SQL

_WRITE = re.compile(
    r"^\s*(insert|update|delete|merge|drop|create|alter|truncate|grant|revoke|attach|detach|copy|pragma|set|"
    r"install|load|call|export|import|vacuum)\b", re.I)
_FILE_FUNCS = re.compile(r"\b(read_csv\w*|read_parquet|read_json\w*|read_text|read_blob|glob|getenv)\s*\(", re.I)


def check_readonly_sql(sql: str) -> str | None:
    """Return a reason string if the SQL is not a single read-only SELECT, else None."""
    stripped = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S).strip().rstrip(";")
    if not stripped:
        return "empty query"
    try:
        import sqlglot
        from sqlglot import exp

        stmts = [s for s in sqlglot.parse(stripped, read="duckdb") if s is not None]
        if len(stmts) != 1:
            return "multiple statements"
        if not isinstance(stmts[0], (exp.Select, exp.Union, exp.Intersect, exp.Except)):
            return f"not a SELECT ({stmts[0].key.upper()})"
        if stmts[0].find(exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter):
            return "write operation inside query"
    except ImportError:  # pragma: no cover - fallback when sqlglot isn't installed
        if ";" in stripped:
            return "multiple statements"
        if _WRITE.match(stripped) or not re.match(r"^\s*(select|with)\b", stripped, re.I):
            return "not a SELECT"
    except Exception as e:  # parse error
        return f"unparseable SQL: {str(e).splitlines()[0]}"
    if _FILE_FUNCS.search(stripped):
        return "file / environment access function"
    return None


# ---------------------------------------------------------------- wrapper


@dataclass
class GuardrailConfig:
    mask_input_pii: bool = True
    mask_output_pii: bool = True
    block_injection: bool = True
    enforce_readonly_sql: bool = True
    injection_threshold: float = 0.6


BLOCKED_MESSAGE = "I can't help with that request."
