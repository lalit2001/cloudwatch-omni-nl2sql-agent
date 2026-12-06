# Text-to-SQL agent with Amazon CloudWatch Omni

A Claude-powered supply-chain SQL agent that runs **outside AWS** (Claude on Azure AI Foundry, Postgres in Docker), with **AWS used only for observability and evaluation** through Amazon CloudWatch Omni.

* **Agent:** a tool-use loop with `describe_table` and `run_sql`. Read-only transactions, 15 s timeout, 200-row cap.
* **Tracing:** AWS Distro for OpenTelemetry (ADOT) + OpenInference. AGENT, LLM and TOOL spans are exported to CloudWatch Logs with Transaction Search, and Omni reads them.
* **Evaluation:** a golden dataset with reference SQL, scored by rule-based and LLM-judge evaluators. Results are written as `gen_ai.evaluation.result` events, so Omni shows them on each trace. The LLM judge runs as its own process and `service.name`, so it never counts as agent traffic.
* **Chat UI:** a static page served by FastAPI, with a run inspector showing the trace ID, SQL, tool calls and rows.
* **LangChain variant:** the same agent on LangChain 1.x with a harness that sets up sessions and tracing.

Repository: https://github.com/lalit2001/cloudwatch-omni-nl2sql-agent · Full walkthrough: [`blog/cloudwatch-omni-nl2sql-agent.md`](blog/cloudwatch-omni-nl2sql-agent.md) · Architecture and configuration reference: [`docs/index.html`](docs/index.html)

![Trace in CloudWatch Omni](blog/images/05-omni-trace-timeline.jpg)

## Setup

```bash
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env     # LLM endpoint + key, DATABASE_URL, AWS keys + region
./aws/setup.sh           # Transaction Search, log groups, evaluation role, online evaluation
```

Then create an Omni domain and space in the same account and Region: CloudWatch console › Omni › Set up Omni › Single account.

## Run

```bash
./run.sh server                         # chat UI at http://localhost:8080
./run.sh cli "Which 5 depots lost the most sales value due to stockouts?"
./run.sh eval                           # golden dataset → scores in CloudWatch and Omni
./run.sh lc "How many depots are there?"  # LangChain variant
TRACES=console ./run.sh cli "…"         # print spans locally, send nothing to AWS
.venv/bin/python aws/export_traces.py --hours 1   # download traces to traces/*.json
.venv/bin/python aws/online_eval.py --disable     # stop continuous AgentCore evaluation
```

## Layout

| Path | Purpose |
|---|---|
| `app/` | Agent loop, read-only DB layer, tracing hook, FastAPI server and chat UI |
| `evals/` | Golden dataset, evaluation runner, and the LLM judge (its own process and agent) |
| `examples/langchain/` | LangChain agent and harness |
| `aws/` | AWS setup, online evaluation config, trace export |
| `run.sh` | Starts any entry point under ADOT with the OpenTelemetry settings Omni needs |
| `docs/index.html` | Architecture, trace lifecycle and configuration reference |
| `blog/` | Write-up with screenshots |

## Notes

* Never commit `.env`. Use an IAM user or role with `AWSXrayWriteOnlyAccess` plus `logs:PutLogEvents` on the eval log group, not root keys.
* `AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true` keeps prompts and answers on spans. Evaluators need them, so treat traces as containing your data.
* Lower X-Ray indexing and online-evaluation sampling from 100% outside testing.
