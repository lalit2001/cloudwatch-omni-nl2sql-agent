"""Writes evaluation scores as OpenTelemetry `gen_ai.evaluation.result` events.

  * CloudWatch Logs (EVAL_LOG_GROUP)  -> Omni shows them on the scored trace (cloud mode)
  * .omni/evaluation-results.jsonl    -> the Omni IDE extension shows them (local mode)

`service` is the agent being *scored*, not the process doing the scoring, so the judge
process can attach scores to the SQL agent's traces while its own spans stay separate.
"""
import json
import time
from pathlib import Path

import boto3

from app.config import AGENT_ENV, AWS_REGION, EVAL_LOG_GROUP

ROOT = Path(__file__).resolve().parent.parent
LOCAL_RESULTS = ROOT / ".omni" / "evaluation-results.jsonl"


class Publisher:
    def __init__(self, cloud: bool, run_id: str, stream_prefix: str = "eval-run"):
        self.cloud = cloud
        self.stream = f"{stream_prefix}-{run_id}"
        LOCAL_RESULTS.parent.mkdir(exist_ok=True)
        if cloud:
            self.logs = boto3.client("logs", region_name=AWS_REGION)
            for create, kw in ((self.logs.create_log_group, {"logGroupName": EVAL_LOG_GROUP}),
                               (self.logs.create_log_stream, {"logGroupName": EVAL_LOG_GROUP, "logStreamName": self.stream})):
                try:
                    create(**kw)
                except self.logs.exceptions.ResourceAlreadyExistsException:
                    pass

    def publish(self, *, service, session_id, trace_id, name, score=None, label=None, explanation="",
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
            "resource": {"attributes": {"service.name": service, "deployment.environment.name": AGENT_ENV}},
            "attributes": attrs,
        }
        flat = {"timestamp": now_ns // 1_000_000, "trace_id": trace_id, "service.name": service, **attrs}
        with LOCAL_RESULTS.open("a") as f:
            f.write(json.dumps(flat) + "\n")
        if self.cloud:
            self.logs.put_log_events(
                logGroupName=EVAL_LOG_GROUP, logStreamName=self.stream,
                logEvents=[{"timestamp": now_ns // 1_000_000, "message": json.dumps(record)}],
            )
