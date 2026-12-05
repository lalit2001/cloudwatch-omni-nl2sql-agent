"""Create (or show) the AgentCore online evaluation that scores the agent's traces
continuously with built-in evaluators. Results appear in CloudWatch Omni's Evaluation dashboard.
Usage: .venv/bin/python aws/online_eval.py [--disable|--delete]"""
import os
import sys
from pathlib import Path

import boto3
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
R = os.environ.get("AWS_REGION", "us-east-1")
NAME = "supplychain_sql_agent_online"
ROLE = "AgentCoreEvaluationRole-sqlagent"
acct = boto3.client("sts").get_caller_identity()["Account"]
c = boto3.client("bedrock-agentcore-control", region_name=R)

existing = [x for x in c.list_online_evaluation_configs()["onlineEvaluationConfigs"]
            if x["onlineEvaluationConfigName"] == NAME]
if existing:
    cid = existing[0]["onlineEvaluationConfigId"]
    if "--delete" in sys.argv:
        c.delete_online_evaluation_config(onlineEvaluationConfigId=cid); print("deleted", cid); sys.exit()
    if "--disable" in sys.argv:
        c.update_online_evaluation_config(onlineEvaluationConfigId=cid, executionStatus="DISABLED"); print("disabled", cid); sys.exit()
    cfg = c.get_online_evaluation_config(onlineEvaluationConfigId=cid)
    print("exists:", cid, cfg.get("status"), cfg.get("executionStatus"))
    sys.exit()

resp = c.create_online_evaluation_config(
    onlineEvaluationConfigName=NAME,
    description="Continuous evaluation of the supplychain NL-to-SQL agent",
    rule={"samplingConfig": {"samplingPercentage": 100.0}},
    dataSourceConfig={"cloudWatchLogs": {
        "logGroupNames": [os.environ["TRACE_LOG_GROUP"]],
        "serviceNames": [os.environ["AGENT_NAME"]],
    }},
    evaluators=[{"evaluatorId": e} for e in (
        "Builtin.Correctness", "Builtin.Helpfulness", "Builtin.GoalSuccessRate", "Builtin.ToolSelectionAccuracy")],
    evaluationExecutionRoleArn=f"arn:aws:iam::{acct}:role/{ROLE}",
    enableOnCreate=True,
)
print("created:", resp.get("onlineEvaluationConfigId"), resp.get("status"), resp.get("executionStatus"))
