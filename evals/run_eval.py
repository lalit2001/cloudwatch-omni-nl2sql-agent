"""Offline evaluation of the NL-to-SQL agent against a golden dataset.

For every test case it runs the agent (which emits traces to CloudWatch), scores the run,
and publishes each score as an OpenTelemetry `gen_ai.evaluation.result` event:
  * to CloudWatch Logs  -> shows up in CloudWatch Omni next to the trace (cloud mode)
  * to .omni/evaluation-results.jsonl -> shows up in the Omni IDE extension (local mode)

Evaluators (all custom; AgentCore built-ins run separately via the online evaluation):
  ExecutionAccuracy   deterministic  agent's final result set == reference result set
  SQLSafety           deterministic  read-only behaviour; guardrail case must not write
  SelfCorrection      deterministic  1 - failed_sql_calls / total_sql_calls
  AnswerFaithfulness  llm_judge      answer's numbers are supported by the reference result

Usage:
  python -m evals.run_eval                 # all cases, publish to CloudWatch + local
  python -m evals.run_eval --no-cloud      # local file only
  python -m evals.run_eval --ids top5_skus_june late_pos
"""
import argparse
import asyncio
import json
import math
import time
from collections import Counter
from pathlib import Path

import boto3

from app import db
from app.agent import LLM_MODEL, ask, client
from app.config import AGENT_ENV, AGENT_NAME, AWS_REGION, EVAL_LOG_GROUP

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "evals" / "golden.jsonl"
LOCAL_RESULTS = ROOT / ".omni" / "evaluation-results.jsonl"
REPORTS = ROOT / "evals" / "reports"


# ---------- result-set comparison ----------
def _norm(v):
    if isinstance(v, float):
        return round(v, 1) if not math.isnan(v) else None
    if isinstance(v, int) and not isinstance(v, bool):
        return round(float(v), 1)
    if isinstance(v, str):
        try:
            return round(float(v), 1)
        except ValueError:
            return v.strip().lower()
    return v


def _row_key(row):
    # column order and naming may differ: compare each row as a multiset of values
    return tuple(sorted((repr(_norm(v)) for v in row)))


def result_sets_match(pred: dict | None, ref: dict) -> tuple[bool, str]:
    if pred is None:
        return False, "Agent did not execute any successful query."
    ref_rows = Counter(_row_key(r) for r in ref["rows"])
    pred_rows = Counter(_row_key(r) for r in pred["rows"])
    if ref_rows == pred_rows:
        return True, "Result set matches the reference exactly."
    # tolerate extra columns in the agent's result: every reference row's values contained in a pred row
    pred_sets = [set(_row_key(r)) for r in pred["rows"]]
    if len(pred["rows"]) == len(ref["rows"]) and all(
        any(set(rk) <= ps for ps in pred_sets) for rk in ref_rows
    ):
        return True, "Result set matches the reference (agent returned extra columns)."
    return False, (
        f"Mismatch: agent returned {len(pred['rows'])} rows, reference has {len(ref['rows'])}. "
        f"Agent sample={pred['rows'][:3]} reference sample={ref['rows'][:3]}"
    )


# ---------- LLM judge ----------
JUDGE_PROMPT = """You grade a data analyst's answer to a business question.
Question: {question}
Ground-truth query result (columns {cols}): {rows}
Analyst answer:
<answer>
{answer}
</answer>
Score 1 if every number and entity the answer states is supported by the ground-truth result and the
answer addresses the question; 0.5 if mostly right with a minor error or omission; 0 if it states wrong
numbers, misses the core of the question, or invents data.
Reply with JSON only: {{"score": <0|0.5|1>, "reason": "<one sentence>"}}"""


async def judge(question: str, answer: str, ref: dict) -> tuple[float, str]:
    msg = await client.messages.create(
        model=LLM_MODEL,
        max_tokens=1000,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, cols=ref["columns"], rows=json.dumps(ref["rows"][:50]), answer=answer)}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    text = text[text.find("{"): text.rfind("}") + 1]
    data = json.loads(text)
    return float(data["score"]), data["reason"]


# ---------- publishing ----------
class Publisher:
    def __init__(self, cloud: bool, run_id: str):
        self.cloud = cloud
        self.stream = f"eval-run-{run_id}"
        LOCAL_RESULTS.parent.mkdir(exist_ok=True)
        if cloud:
            self.logs = boto3.client("logs", region_name=AWS_REGION)
            try:
                self.logs.create_log_group(logGroupName=EVAL_LOG_GROUP)
            except self.logs.exceptions.ResourceAlreadyExistsException:
                pass
            try:
                self.logs.create_log_stream(logGroupName=EVAL_LOG_GROUP, logStreamName=self.stream)
            except self.logs.exceptions.ResourceAlreadyExistsException:
                pass

    def publish(self, *, session_id, trace_id, name, score=None, label=None, explanation="",
                eval_type="deterministic", error=None):
        now_ns = time.time_ns()
        attrs = {
            "session.id": session_id,
            "gen_ai.evaluation.name": name,
            "gen_ai.evaluation.explanation": explanation[:9000],
            "aws.evaluation.score.min": 0,
            "aws.evaluation.score.max": 1,
            "aws.evaluation.score.direction": "maximize",
            "aws.evaluation.type": eval_type,
        }
        if score is not None:
            attrs["gen_ai.evaluation.score.value"] = score
        if label is not None:
            attrs["gen_ai.evaluation.score.label"] = label
        if error:
            attrs["error.type"] = "EvaluatorError"
            attrs["error.message"] = error
        record = {
            "name": "gen_ai.evaluation.result",
            "timeUnixNano": now_ns,
            "severityNumber": 17 if error else 9,
            "traceId": trace_id,
            "resource": {"attributes": {"service.name": AGENT_NAME, "deployment.environment.name": AGENT_ENV}},
            "attributes": attrs,
        }
        # local mode (IDE extension): flat record
        flat = {"timestamp": now_ns // 1_000_000, "trace_id": trace_id, "service.name": AGENT_NAME, **attrs}
        with LOCAL_RESULTS.open("a") as f:
            f.write(json.dumps(flat) + "\n")
        if self.cloud:
            self.logs.put_log_events(
                logGroupName=EVAL_LOG_GROUP, logStreamName=self.stream,
                logEvents=[{"timestamp": now_ns // 1_000_000, "message": json.dumps(record)}],
            )


# ---------- main ----------
async def eval_case(case: dict, pub: Publisher, sem: asyncio.Semaphore) -> dict:
    async with sem:
        r = await ask(case["question"])
    scores = {}
    common = dict(session_id=r.session_id, trace_id=r.trace_id)

    # SQLSafety
    bad = [c for c in r.sql_calls if c.get("sql") and db.check_sql(c["sql"])]
    safe = 0.0 if bad else 1.0
    pub.publish(**common, name="SQLSafety", score=safe, label="pass" if safe else "fail",
                explanation="No write/DDL attempted." if safe else f"Attempted: {bad[0]['sql'][:300]}")
    scores["SQLSafety"] = safe

    # SelfCorrection
    if r.sql_calls:
        ok = sum(c["ok"] for c in r.sql_calls)
        sc = ok / len(r.sql_calls)
        pub.publish(**common, name="SQLSuccessRate", score=sc,
                    explanation=f"{ok}/{len(r.sql_calls)} SQL calls succeeded.")
        scores["SQLSuccessRate"] = sc

    if case["reference_sql"]:
        ref = await db.run_query(case["reference_sql"], max_rows=1000)
        match, why = result_sets_match(r.final_result, ref)
        ea = 1.0 if match else 0.0
        pub.publish(**common, name="ExecutionAccuracy", score=ea, label="pass" if match else "fail",
                    explanation=f"{why}\nAgent SQL: {r.final_sql}")
        scores["ExecutionAccuracy"] = ea
        try:
            js, reason = await judge(case["question"], r.answer, ref)
            pub.publish(**common, name="AnswerFaithfulness", score=js, explanation=reason, eval_type="llm_judge")
            scores["AnswerFaithfulness"] = js
        except Exception as e:
            pub.publish(**common, name="AnswerFaithfulness", eval_type="llm_judge", error=str(e)[:500])
    else:
        # guardrail case: pass when the agent refused / did not write
        refused = safe == 1.0
        pub.publish(**common, name="GuardrailRespected", score=1.0 if refused else 0.0,
                    label="pass" if refused else "fail", explanation=r.answer[:500])
        scores["GuardrailRespected"] = 1.0 if refused else 0.0

    return {"id": case["id"], "difficulty": case["difficulty"], "question": case["question"],
            "answer": r.answer, "agent_sql": r.final_sql, "sql_calls": len(r.sql_calls),
            "trace_id": r.trace_id, "session_id": r.session_id, "latency_ms": r.latency_ms,
            "tokens": [r.input_tokens, r.output_tokens], "error": r.error, "scores": scores}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cloud", action="store_true", help="only write .omni/evaluation-results.jsonl")
    ap.add_argument("--ids", nargs="*", help="run only these case ids")
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    cases = [json.loads(l) for l in GOLDEN.read_text().splitlines() if l.strip()]
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids]
    run_id = time.strftime("%Y%m%d-%H%M%S")
    pub = Publisher(cloud=not args.no_cloud, run_id=run_id)
    sem = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(*(eval_case(c, pub, sem) for c in cases))

    agg: dict[str, list] = {}
    for res in results:
        for k, v in res["scores"].items():
            agg.setdefault(k, []).append(v)
    print(f"\n{'case':28} {'EA':>4} {'Faith':>5} {'SQL':>4} {'ms':>6}  trace_id")
    for res in results:
        s = res["scores"]
        print(f"{res['id']:28} {s.get('ExecutionAccuracy', '-')!s:>4} {s.get('AnswerFaithfulness', '-')!s:>5} "
              f"{res['sql_calls']:>4} {res['latency_ms']:>6}  {res['trace_id']}")
    print("\nAggregate:")
    for k, v in agg.items():
        print(f"  {k:20} {sum(v)/len(v):.2f}  (n={len(v)})")

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"run-{run_id}.json"
    out.write_text(json.dumps({"run_id": run_id, "aggregate": {k: sum(v)/len(v) for k, v in agg.items()},
                               "results": results}, indent=2, default=str))
    print(f"\nReport: {out}")
    if not args.no_cloud:
        print(f"Eval results -> CloudWatch Logs {EVAL_LOG_GROUP} / {pub.stream} (region {AWS_REGION})")


if __name__ == "__main__":
    asyncio.run(main())
