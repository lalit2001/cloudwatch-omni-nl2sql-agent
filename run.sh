#!/usr/bin/env bash
# Run any entry point under ADOT so traces go to CloudWatch (Omni reads them from there).
#   ./run.sh cli "Which depots lost the most sales to stockouts?"
#   ./run.sh server                 # HTTP on :8080  (POST /invocations)
#   ./run.sh eval [--ids ...]       # golden-dataset evaluation
#   TRACES=console ./run.sh cli "..."   # print spans locally instead of exporting
set -euo pipefail
cd "$(dirname "$0")"
set -a; source .env; set +a
for v in AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; do [ -z "${!v:-}" ] && unset $v; done  # unset-empty

# The LangChain example reports as its own agent and uses only the OpenInference LangChain instrumentor.
if [ "${1:-}" = lc ]; then
  AGENT_NAME="${LC_AGENT_NAME:-supplychain-langchain-agent}"
  export OTEL_PYTHON_DISABLED_INSTRUMENTATIONS="${OTEL_PYTHON_DISABLED_INSTRUMENTATIONS:-asyncpg,sqlalchemy,botocore,boto3sqs,urllib3,requests,anthropic,aws_langchain}"
fi
export AGENT_NAME
export AGENT_OBSERVABILITY_ENABLED=true
export ANTHROPIC_OPEN_TELEMETRY="${ANTHROPIC_OPEN_TELEMETRY:-false}"   # SDK built-in spans would duplicate the OpenInference LLM spans
export AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true      # keep prompts/outputs on spans (evaluators need them)
export OTEL_PYTHON_DISTRO=aws_distro
export OTEL_PYTHON_CONFIGURATOR=aws_configurator
export OTEL_RESOURCE_ATTRIBUTES="service.name=${AGENT_NAME},deployment.environment.name=${AGENT_ENV},aws.log.group.names=${TRACE_LOG_GROUP}"
export OTEL_EXPORTER_OTLP_TRACES_HEADERS="x-aws-log-group=${TRACE_LOG_GROUP},x-aws-log-stream=spans"
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
export OTEL_TRACES_EXPORTER="${TRACES:-otlp}"
export OTEL_LOGS_EXPORTER=none
export OTEL_METRICS_EXPORTER=none
export AWS_REGION AWS_DEFAULT_REGION="${AWS_REGION}"
# only trace our agent + LLM + HTTP server; skip noisy DB driver spans
export OTEL_PYTHON_DISABLED_INSTRUMENTATIONS="${OTEL_PYTHON_DISABLED_INSTRUMENTATIONS:-asyncpg,sqlalchemy,botocore,boto3sqs,urllib3,requests}"

PY=.venv/bin/opentelemetry-instrument
case "${1:-}" in
  cli)    shift; exec $PY .venv/bin/python -m app.cli "$@" ;;
  server) exec $PY .venv/bin/uvicorn app.server:app --host 0.0.0.0 --port 8080 ;;
  eval)   shift; exec $PY .venv/bin/python -m evals.run_eval "$@" ;;
  lc)     shift; exec $PY .venv/bin/python -m examples.langchain.harness "$@" ;;
  *) echo "usage: $0 {cli \"question\"|server|eval [--no-cloud] [--ids ...]|lc [\"question\"]}"; exit 1 ;;
esac
