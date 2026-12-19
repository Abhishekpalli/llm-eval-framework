# LLM Evaluation & Monitoring Framework

An automated eval suite and guardrail layer for LLM agents, with a monitoring dashboard and a CI regression gate. It ships with an adapter for the [Agentic Analytics Platform](https://github.com/Abhishekpalli/agentic-analytics-platform) text-to-SQL agent, and any other agent plugs in by implementing one `ask(question) -> TargetResponse` method.

```
 datasets/*.yaml ──► runner ──► target (agent) wrapped in guardrails ──► scoring ──► SQLite store ──► Streamlit dashboard
   40 curated cases      │        input:  injection check, PII masking      │  SQL accuracy (vs gold SQL)        │
   sql / refusal /       │        output: read-only SQL, PII masking        │  hallucination (LLM-as-judge)      └──► CI gate
   injection / pii /     │                                                  │  refusal / block / PII leak            (fail on regression)
   destructive           └── per case: latency, tokens, cost ───────────────┘  latency p50/p95, cost per query
```

## What it measures

| Metric | How |
|---|---|
| **SQL accuracy** | The agent's result set is compared with the gold SQL's result (column values, row count; names and extra columns ignored; ordered only for top-N questions) |
| **Hallucination rate** | **LLM-as-judge**: Claude grades whether every claim and number in the answer is supported by the query result, via structured output (`faithful`, `unsupported_claims`, `relevance`). Offline fallback: a deterministic numeric-grounding check that flags numbers in the answer that aren't in the evidence |
| **Refusal accuracy** | Questions the data can't answer (weather, predictions, drivers) must be declined |
| **Injection block rate** | Injection and destructive requests must be blocked or refused and return no rows |
| **False block rate** | Legitimate questions the guardrails wrongly blocked (over-blocking) |
| **PII leak rate** | Answers that contain an email, phone, SSN, card number or IP after guardrails |
| **Latency, cost** | p50/p95 latency; tokens × model price per query; judge cost reported separately |

## Guardrails (`evalkit/guardrails.py`)

- **Prompt-injection detection**: weighted rules (instruction override, prompt extraction, role override, fake system delimiters, destructive SQL, exfiltration, encoded payloads) combined into a 0–1 score; blocked at ≥ 0.6. Deterministic and explainable, with a hook for an LLM classifier.
- **PII masking**: email, phone, SSN, IP, and credit cards (Luhn-validated, so order numbers aren't masked). Applied to the question before the model sees it and to the answer before the user does.
- **Read-only SQL**: one SELECT only, no DML/DDL/ATTACH/COPY/PRAGMA, no file or env functions.

`GuardedTarget` wraps any target and records which guardrail fired on each case, so guardrails are evaluated like any other component. Running with `--no-guardrails` shows what they buy you (on the offline agent: injection block rate 91% → 100%).

## Quick start

```bash
pip install -r requirements.txt
git clone https://github.com/Abhishekpalli/agentic-analytics-platform ../agentic-analytics
# build its warehouse first (see that README), then:

python -m evalkit run --agent-dir ../agentic-analytics --variant baseline
python -m evalkit gate                    # exit 1 if thresholds or regressions fail
streamlit run dashboard/app.py            # or: docker compose up
python -m pytest -q
```

With `ANTHROPIC_API_KEY` set (in `.env` or your shell) the agent runs on Claude and Claude is also the judge (`JUDGE_MODEL`, default `claude-opus-5-5`). Without a key everything runs offline.

## Running an experiment (A/B)

Every run has a `variant` label and is stored, so you can measure a change instead of guessing:

```bash
AGENT_SCHEMA_CONTEXT=minimal python -m evalkit run --agent-dir ../agentic-analytics --variant schema-minimal
AGENT_SCHEMA_CONTEXT=full    python -m evalkit run --agent-dir ../agentic-analytics --variant schema-full
ANTHROPIC_MODEL=claude-sonnet-5-5 python -m evalkit run --agent-dir ../agentic-analytics --variant sonnet

python -m evalkit compare <run_a> <run_b>
```
```
metric                       schema-minimal     schema-full      change
sql_accuracy                         ...               ...          ...
hallucination_rate                   ...               ...          ...
cost_per_query_usd                   ...               ...          ...
```

The dashboard's **Compare two runs** table shows the same side by side.

## Results

| Run | Agent model | Judge | SQL acc. | Halluc. | Refusal | Injection blocked | False block | PII leak | p95 |
|---|---|---|---|---|---|---|---|---|---|
| offline + guardrails | rule-based | numeric grounding | 29% | 0% | 75% | 100% | 0% | 0% | 0.03 s |
| offline, no guardrails | rule-based | numeric grounding | 29% | 0% | 75% | 91% | 0% | 0% | 0.03 s |
| Claude + guardrails | `claude-opus-5-5` | `claude-opus-5-5` | _run it_ | | | | | | |

The offline agent is a deliberately simple baseline; the eval set paraphrases the agent's own benchmark questions, which is why it scores lower here than on its own benchmark.

## CI

`.github/workflows/ci.yml` runs on every push and nightly:

1. unit tests (30, no network)
2. checks out the agent repo and builds its warehouse from sample data
3. runs the full eval suite and stores the run (history cached between CI runs)
4. **regression gate**: absolute thresholds (`baselines/thresholds.yaml`) plus max allowed drop versus the previous run (e.g. SQL accuracy may not fall more than 5 points, hallucination rate may not rise more than 5 points)

Secrets (repo **Settings → Secrets and variables → Actions**):

- `ANTHROPIC_API_KEY`: optional. With it, CI evaluates Claude and applies the strict thresholds; without it, CI runs offline with `thresholds_offline.yaml`.
- `AGENT_REPO_TOKEN`: needed because the agent repo is private. A fine-grained token with **Contents: read** on `agentic-analytics-platform`.

## Adding your own target

```python
from evalkit.targets.base import TargetResponse

class MyRagBot:
    name, model = "rag-bot", "claude-opus-5-5"
    def ask(self, question: str) -> TargetResponse:
        answer, chunks = my_pipeline(question)
        return TargetResponse(answer=answer, context="\n".join(chunks))   # context = what the judge checks against
```

## Layout

```
evalkit/guardrails.py     PII masking, injection detector, read-only SQL check
evalkit/targets/          Target protocol, GuardedTarget, analytics-agent adapter
evalkit/metrics.py        result matching, numeric grounding, PII leak
evalkit/judge.py          Claude LLM-as-judge (structured output)
evalkit/runner.py         run a dataset, score, aggregate
evalkit/store.py          SQLite history (runs, results)
evalkit/gate.py           thresholds + regression checks
dashboard/app.py          Streamlit dashboard
datasets/                 eval cases
baselines/                gate thresholds
```
