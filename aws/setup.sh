#!/usr/bin/env bash
# One-time AWS setup for observability + evaluation. Idempotent.
#  1. Transaction Search (spans -> CloudWatch Logs), 100% indexing for this dev account
#  2. Log groups for traces and custom eval results, + resource policy so X-Ray can write spans
#  3. IAM execution role + AgentCore online evaluation with built-in evaluators
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source .env; set +a
for v in AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; do [ -z "${!v:-}" ] && unset $v; done  # unset-empty
R="$AWS_REGION"
ACCT=$(aws sts get-caller-identity --query Account --output text)
echo "Account $ACCT  Region $R"

echo "== 1. Transaction Search"
aws logs put-resource-policy --region "$R" --policy-name AWSXRayTransactionSearch --policy-document "{
  \"Version\":\"2012-10-17\",\"Statement\":[{\"Sid\":\"TransactionSearchXRayAccess\",\"Effect\":\"Allow\",
  \"Principal\":{\"Service\":\"xray.amazonaws.com\"},\"Action\":\"logs:PutLogEvents\",
  \"Resource\":[\"arn:aws:logs:$R:$ACCT:log-group:aws/spans:*\",\"arn:aws:logs:$R:$ACCT:log-group:/aws/application-signals/data:*\",
               \"arn:aws:logs:$R:$ACCT:log-group:$TRACE_LOG_GROUP:*\"],
  \"Condition\":{\"ArnLike\":{\"aws:SourceArn\":\"arn:aws:xray:$R:$ACCT:*\"},\"StringEquals\":{\"aws:SourceAccount\":\"$ACCT\"}}}]}" >/dev/null
aws xray update-trace-segment-destination --region "$R" --destination CloudWatchLogs >/dev/null || true
aws xray update-indexing-rule --region "$R" --name Default --rule '{"Probabilistic":{"DesiredSamplingPercentage":100}}' >/dev/null
aws xray get-trace-segment-destination --region "$R"

echo "== 2. Log groups"
for g in "$TRACE_LOG_GROUP" "$EVAL_LOG_GROUP"; do
  aws logs create-log-group --region "$R" --log-group-name "$g" 2>/dev/null || true
  aws logs put-retention-policy --region "$R" --log-group-name "$g" --retention-in-days 30
done
aws logs create-log-stream --region "$R" --log-group-name "$TRACE_LOG_GROUP" --log-stream-name spans 2>/dev/null || true

echo "== 3. Online evaluation (AgentCore Evaluations, built-in evaluators)"
ROLE=AgentCoreEvaluationRole-sqlagent
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document "{
    \"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Principal\":{\"Service\":\"bedrock-agentcore.amazonaws.com\"},
    \"Action\":\"sts:AssumeRole\",\"Condition\":{\"StringEquals\":{\"aws:SourceAccount\":\"$ACCT\"},
    \"ArnLike\":{\"aws:SourceArn\":[\"arn:aws:bedrock-agentcore:$R:$ACCT:evaluator/*\",\"arn:aws:bedrock-agentcore:$R:$ACCT:online-evaluation-config/*\"]}}}]}" >/dev/null
  aws iam put-role-policy --role-name "$ROLE" --policy-name eval --policy-document "{
    \"Version\":\"2012-10-17\",\"Statement\":[
     {\"Effect\":\"Allow\",\"Action\":[\"logs:DescribeLogGroups\",\"logs:GetQueryResults\",\"logs:StartQuery\"],\"Resource\":\"*\"},
     {\"Effect\":\"Allow\",\"Action\":[\"logs:CreateLogGroup\",\"logs:CreateLogStream\",\"logs:PutLogEvents\"],\"Resource\":\"arn:aws:logs:$R:$ACCT:log-group:/aws/bedrock-agentcore/evaluations/*\"},
     {\"Effect\":\"Allow\",\"Action\":[\"logs:DescribeIndexPolicies\",\"logs:PutIndexPolicy\"],\"Resource\":[\"arn:aws:logs:$R:$ACCT:log-group:aws/spans\",\"arn:aws:logs:$R:$ACCT:log-group:aws/spans:*\",\"arn:aws:logs:$R:$ACCT:log-group:$TRACE_LOG_GROUP\",\"arn:aws:logs:$R:$ACCT:log-group:$TRACE_LOG_GROUP:*\"]}]}"
  echo "created role $ROLE (waiting for IAM propagation)"; sleep 10
fi
.venv/bin/python aws/online_eval.py
echo "Done. Traces: $TRACE_LOG_GROUP   Custom evals: $EVAL_LOG_GROUP   AgentCore evals: /aws/bedrock-agentcore/evaluations/*"
