#!/usr/bin/env bash
# Starts an entry point under ADOT. Every setting comes from .env.
#   ./run.sh cli "Which depots lost the most sales to stockouts?"
#   ./run.sh server                      # chat UI on http://localhost:8080
#   ./run.sh eval [--no-cloud] [--ids …] # golden-dataset evaluation
#   ./run.sh lc ["question"]             # LangChain example
#   ./run.sh judge <jobs> <scores>       # LLM judge, own service.name (eval starts it)
#   OTEL_TRACES_EXPORTER=console ./run.sh cli "…"   # print spans instead of exporting
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || { echo "Missing .env. Copy .env.example to .env and fill it in."; exit 1; }

load_env() { set -a; source .env; set +a; }
load_env
# The LangChain example and the eval judge report under their own service.name:
# override, then reload so the derived OpenTelemetry values follow.
case "${1:-}" in
  lc)    export AGENT_NAME="$LC_AGENT_NAME" OTEL_PYTHON_DISABLED_INSTRUMENTATIONS="$LC_DISABLED_INSTRUMENTATIONS"; load_env ;;
  judge) export AGENT_NAME="$JUDGE_AGENT_NAME"; load_env ;;
esac
# Empty AWS keys must not hide ~/.aws/credentials.
for v in AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN; do [ -z "${!v:-}" ] && unset "$v"; done

PY=.venv/bin/opentelemetry-instrument
case "${1:-}" in
  cli)    shift; exec $PY .venv/bin/python -m app.cli "$@" ;;
  server) exec $PY .venv/bin/uvicorn app.server:app --host 0.0.0.0 --port 8080 ;;
  eval)   shift; exec $PY .venv/bin/python -m evals.run_eval "$@" ;;
  lc)     shift; exec $PY .venv/bin/python -m examples.langchain.harness "$@" ;;
  judge)  shift; exec $PY .venv/bin/python -m evals.judge "$@" ;;   # started by eval
  *) echo "usage: $0 {cli \"question\"|server|eval [--no-cloud] [--ids ...]|lc [\"question\"]}"; exit 1 ;;
esac
