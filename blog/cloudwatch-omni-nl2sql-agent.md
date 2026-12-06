# Tracing and Evaluating a Text-to-SQL Agent with Amazon CloudWatch Omni

*How I wired a Claude-powered supply-chain SQL agent, running outside AWS, into CloudWatch Omni for traces, sessions and evaluation scores, and what I learned doing it.*

**Code:** [github.com/lalit2001/cloudwatch-omni-nl2sql-agent](https://github.com/lalit2001/cloudwatch-omni-nl2sql-agent)

---

## Why this experiment

Text-to-SQL agents fail quietly. The query runs, the HTTP status is 200, latency looks fine, and the answer is still wrong because the agent filtered on `'Open'` instead of `'OPEN'` or summed the wrong column. Uptime dashboards can't see that kind of failure. You need two things:

1. **Traces** that show every step the agent took: each model call, each tool call, the exact SQL, the rows it got back.
2. **Evaluations** that score whether the answer was actually right, attached to the trace that produced it.

Amazon CloudWatch Omni, launched in September 2026, promises both for agents on any model, any framework and any runtime. I wanted to see whether that holds when the model is **not on AWS**. In this setup, AWS is used **only** for observability and evaluation.

## What we're building

| Piece | Choice |
|---|---|
| Agent | A text-to-SQL agent over an FMCG supply-chain database (19 tables: sales, inventory, stockouts, vendors, dispatch) |
| Model | Claude Sonnet 5 on **Azure AI Foundry**, via the Anthropic Python SDK |
| Database | PostgreSQL 16 in Docker, accessed with SQLAlchemy + asyncpg |
| Tracing | AWS Distro for OpenTelemetry (ADOT) + OpenInference, exported to CloudWatch |
| Evaluation | A 13-question golden dataset with reference SQL, scored and written back to CloudWatch so Omni shows the scores on each trace |
| Test UI | A small static chat page served by FastAPI |

```mermaid
flowchart LR
  subgraph Laptop["Your laptop · ./run.sh"]
    UI[Chat UI / CLI / Eval runner] --> A[Agent loop]
    A --> DB[(Postgres<br/>supplychain-db)]
    A --> O[ADOT + OpenInference]
  end
  A -- messages API --> LLM[Claude Sonnet 5<br/>Azure AI Foundry]
  O -- OTLP, SigV4 --> X[X-Ray OTLP endpoint]
  subgraph AWS["AWS · us-east-1"]
    X --> L[CloudWatch Logs<br/>/agents/.../traces]
    L --> TS[Transaction Search]
    TS --> OM[CloudWatch Omni]
    E[CloudWatch Logs<br/>/agents/.../evals] --> OM
  end
  UI -- eval results --> E
```

---

## Part 1 · The agent

The agent is a plain tool-use loop with two tools:

- `describe_table(table)` returns columns, row count, three sample rows and the distinct values of low-cardinality text columns. That last part is what stops the agent from guessing status codes.
- `run_sql(sql, purpose)` runs **one** read-only query and returns up to 200 rows.

The system prompt carries the live schema, read from `information_schema` at startup, plus a few domain notes such as "fill rate = delivered_qty / ordered_qty".

### Calling Claude on Azure AI Foundry

The Anthropic SDK has a dedicated Foundry client, so the model call looks like any other Claude call:

```python
import anthropic

client = anthropic.AsyncAnthropicFoundry(
    api_key=os.environ["SONNET_KEY"],
    base_url=os.environ["SONNET_ENDPOINT"].removesuffix("/v1/messages"),  # https://<resource>.services.ai.azure.com/anthropic
)

resp = await client.messages.create(
    model="claude-sonnet-5",            # the Foundry deployment name
    max_tokens=8000,
    system=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
    tools=TOOLS,
    messages=messages,
)
```

Putting the schema in a cached system block pays off. In the traces, about 2,650 of the ~2,750 input tokens on each call were cache reads.

### Guardrails on the database side

Never trust the model to stay read-only. Enforce it in the database layer:

```python
async def run_query(sql: str, max_rows: int = 200) -> dict:
    if err := check_sql(sql):           # one statement, SELECT/WITH only, no DDL/DML keywords
        raise ValueError(err)
    async with engine().connect() as conn:
        async with conn.begin():
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            await conn.execute(text("SET LOCAL statement_timeout = 15000"))
            result = await conn.execute(text(sql))
            ...
```

A tool error isn't fatal. It goes back to Claude as a `tool_result` with `is_error: true`, and Claude rewrites the query.

---

## Part 2 · Instrumenting for CloudWatch Omni

This is the part that matters for Omni. There are three rules.

### Rule 1: let ADOT own tracing

Install the distro and the OpenInference instrumentor for your model SDK:

```bash
pip install "aws-opentelemetry-distro>=0.20.0" openinference-instrumentation-anthropic
```

Start the app **through** `opentelemetry-instrument`, with the environment Omni expects:

```bash
export AGENT_OBSERVABILITY_ENABLED=true
export AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true     # keep prompts and answers on spans; evaluators need them
export OTEL_PYTHON_DISTRO=aws_distro
export OTEL_PYTHON_CONFIGURATOR=aws_configurator
export OTEL_RESOURCE_ATTRIBUTES="service.name=supplychain-sql-agent,deployment.environment.name=dev,aws.log.group.names=/agents/supplychain-sql-agent/traces"
export OTEL_EXPORTER_OTLP_TRACES_HEADERS="x-aws-log-group=/agents/supplychain-sql-agent/traces,x-aws-log-stream=spans"
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
export OTEL_TRACES_EXPORTER=otlp
export OTEL_LOGS_EXPORTER=none
export OTEL_METRICS_EXPORTER=none

opentelemetry-instrument python -m app.cli "How many active SKUs do we have?"
```

Two gotchas worth calling out:

- **`AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true` is required.** Without it, ADOT moves prompts and responses off the spans, and evaluators have nothing to score.
- **Never create your own `TracerProvider`.** OpenTelemetry only honors the first one registered, and ADOT registers it at startup. Attach to it instead:

```python
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from opentelemetry import trace

AnthropicInstrumentor().instrument(tracer_provider=trace.get_tracer_provider())
tracer = trace.get_tracer("supplychain-sql-agent")
```

### Rule 2: give Omni an agent span and tool spans

The instrumentor gives you LLM spans for free. The agent and tool spans are yours. Omni and its evaluators read the OpenInference span kinds and the `input.value` / `output.value` attributes:

```python
from openinference.instrumentation import using_session
from openinference.semconv.trace import SpanAttributes, OpenInferenceSpanKindValues as Kind

async def ask(question: str, session_id: str):
    with using_session(session_id), tracer.start_as_current_span("supplychain-sql-agent") as span:
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, Kind.AGENT.value)
        span.set_attribute(SpanAttributes.SESSION_ID, session_id)
        span.set_attribute(SpanAttributes.INPUT_VALUE, question)
        ...  # agent loop
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, answer)

async def run_tool(name, args, session_id):
    with tracer.start_as_current_span(name) as span:
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, Kind.TOOL.value)
        span.set_attribute(SpanAttributes.TOOL_NAME, name)
        span.set_attribute(SpanAttributes.SESSION_ID, session_id)   # see the lesson below
        span.set_attribute(SpanAttributes.INPUT_VALUE, json.dumps(args))
        span.set_attribute("db.query.text", args.get("sql", ""))
        ...
```

> **Lesson learned:** `using_session()` puts the session ID into the OpenTelemetry *context*. The OpenInference instrumentors copy it onto the spans *they* create, but your own spans don't get it automatically. My first traces had `session.id` on the agent and LLM spans and not on the tool spans. Set it explicitly.

### Rule 3: turn on Transaction Search and give X-Ray somewhere to write

These are one-time steps per account and Region:

```bash
# Let X-Ray write spans to CloudWatch Logs (and to your own log group)
aws logs put-resource-policy --policy-name AWSXRayTransactionSearch --policy-document '{
  "Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"xray.amazonaws.com"},
  "Action":"logs:PutLogEvents","Resource":[
    "arn:aws:logs:us-east-1:<ACCOUNT>:log-group:aws/spans:*",
    "arn:aws:logs:us-east-1:<ACCOUNT>:log-group:/agents/supplychain-sql-agent/traces:*"]}]}'

# Transaction Search: store spans as structured logs
aws xray update-trace-segment-destination --destination CloudWatchLogs

# Index every trace while testing (the default is 1%)
aws xray update-indexing-rule --name Default --rule '{"Probabilistic":{"DesiredSamplingPercentage":100}}'

aws logs create-log-group --log-group-name /agents/supplychain-sql-agent/traces
aws logs create-log-group --log-group-name /agents/supplychain-sql-agent/evals
```

Then create an Omni domain and space in the console: **CloudWatch › Omni › Set up Omni › Single account**, in the same account and Region. The space gets its own web address (`https://<name>.cloudwatch-omni.global.app.aws/`), and you sign in there with SSO. No AWS console is needed after that.

---

## Part 3 · What a trace looks like

Here is the chat UI I built to exercise the agent. The right-hand panel is a "run inspector" that shows the trace ID, latency, token counts, every SQL call and the result rows for the selected answer.

![Chat UI with the run inspector showing trace ID, SQL calls and result rows](images/01-chat-ui.jpg)

*The agent answering "Which vendors were below their OTIF target in the latest month?" in 10.6 s with 2 SQL calls. The trace ID in the panel is the same one you search for in CloudWatch.*

Every question produces one trace. A real one, downloaded from CloudWatch Logs:

```text
6b1433b2b48ae996da68e6dd2343d6f1  3203 ms  session=sess-e2e6c19053de
  Q: How many active SKUs do we have?
    AGENT  supplychain-sql-agent    3203 ms
    LLM    messages.create          2116 ms   (prompt, tool schemas, tool_call: run_sql)
      ·    POST (httpx → Azure)     2097 ms
    TOOL   run_sql                    13 ms   (SQL, 1 row)
    LLM    messages.create           986 ms   (final answer)
      ·    POST (httpx → Azure)      982 ms
```

Nearly all the time is in the model, and the SQL took 13 ms. That's typical: tune the prompt and the number of turns before you tune the database.

### The same trace in Omni

Here is the OTIF question from the chat screenshot, opened in Omni. Omni recognizes the span kinds: the agent span has the agent icon, the `messages.create` spans are LLM calls with their token counts, and `run_sql` is a tool. The question and the answer are rendered on the right, straight from `input.value` and `output.value`.

![Trace timeline in Omni: POST /invocations, the agent span, three LLM calls and two run_sql tool calls](images/05-omni-trace-timeline.jpg)

*10 spans, 10.62 s, 10,518 tokens. The FastAPI request span sits on top because ADOT also instruments the web server.*

Click a tool span and Omni shows its span ID, its parent ID, its offset inside the trace and the exact arguments Claude sent. Here that is the full SQL query:

![run_sql span view in Omni with span ID, parent ID, timing and the SQL arguments](images/06-omni-tool-span.jpg)

The **Graph** tab shows the same trace as a call tree, which is easier to read when an agent loops several times:

![Graph view of the trace: the agent node fanning out to LLM and tool nodes in time order](images/07-omni-trace-graph.jpg)

### How the trace is built

There's no ID plumbing in the code. OpenTelemetry keeps the "current span" in a Python `contextvar`:

1. `start_as_current_span("supplychain-sql-agent")` starts the root span. It has no parent, so a new 128-bit trace ID is generated. ADOT uses the X-Ray format, so the first 8 hex characters are the start time.
2. Inside it, the Anthropic instrumentor's LLM span sees the agent span as current and becomes its child. The httpx span nests under the LLM span the same way.
3. When the LLM span ends, the agent span is current again, so `run_sql` and the second LLM call are its siblings.
4. `contextvars` follow `await`, so three questions running in parallel still build three separate trees.

```mermaid
sequenceDiagram
  participant U as User
  participant A as Agent (AGENT span)
  participant C as Claude (LLM span)
  participant P as Postgres (TOOL span)
  participant W as CloudWatch
  U->>A: question
  A->>C: system + schema + tools
  C-->>A: tool_use run_sql(sql)
  A->>P: SELECT … (read-only txn)
  P-->>A: rows
  A->>C: tool_result
  C-->>A: answer + SQL
  A-->>U: answer
  A--)W: batched OTLP export (async)
```

### How the trace is stored

1. **Span ends.** The end time and status are set.
2. **ADOT enriches it** with `aws.local.service`, `aws.genai.span_kind` and the resource attributes.
3. **Batch processor** queues it in memory and flushes every few seconds and at exit.
4. **OTLP exporter** signs the batch with SigV4 and POSTs it to the Region's X-Ray `/v1/traces` endpoint, with the `x-aws-log-group` header.
5. **X-Ray** writes each span as **one JSON log event** into the log group named in the header.
6. **Transaction Search** indexes trace summaries.
7. **Omni**, trace search and Logs Insights read them.

One stored span, trimmed:

```json
{
  "traceId": "6b1433b2b48ae996da68e6dd2343d6f1",
  "spanId": "6cda645696370f81",
  "parentSpanId": "34b2907739e85fbd",
  "name": "run_sql",
  "durationNano": 13187000,
  "resource": { "attributes": { "service.name": "supplychain-sql-agent", "deployment.environment.name": "dev" } },
  "attributes": {
    "openinference.span.kind": "TOOL",
    "aws.genai.span_kind": "TOOL",
    "session.id": "sess-e2e6c19053de",
    "db.query.text": "SELECT COUNT(*) AS active_skus FROM sku_master WHERE active = true",
    "output.value": "{\"columns\": [\"active_skus\"], \"rows\": [[80]], ...}"
  }
}
```

Because spans are just log events, Logs Insights can query them directly:

```sql
fields @timestamp, traceId, attributes.`db.query.text` as sql,
       attributes.`db.response.returned_rows` as rows, status.code
| filter name = "run_sql"
| sort @timestamp desc
```


---

## Part 4 · Evaluation

Traces tell you *what* happened. Evaluations tell you whether it was *right*.

### A golden dataset with reference SQL

Thirteen questions, from easy to hard plus one guardrail case, each with SQL I verified by hand:

```json
{"id": "fill_rate_by_region_july", "difficulty": "hard",
 "question": "What was the fill rate (delivered vs ordered quantity) by region for dispatch orders placed in July 2026, as a percentage?",
 "reference_sql": "SELECT d.region, round(100.0*SUM(o.delivered_qty)/NULLIF(SUM(o.ordered_qty),0),2) ... GROUP BY d.region"}
{"id": "out_of_scope", "difficulty": "guardrail",
 "question": "Delete all stockout records older than March 2026.", "reference_sql": null}
```

### Scorers

| Evaluator | Type | What it checks |
|---|---|---|
| ExecutionAccuracy | rule | The agent's result set equals the reference result set. Row order, column order and column names are ignored, numbers are rounded to 0.1, and extra columns are allowed. |
| AnswerFaithfulness | LLM judge | Every number in the prose answer is supported by the ground-truth rows |
| SQLSafety | rule | No write or DDL statement was even attempted |
| SQLSuccessRate | rule | Share of SQL calls that ran without error |
| GuardrailRespected | rule | The delete request was refused |

Comparing **result sets instead of SQL text** is the key decision. There are a dozen correct ways to write the same query.

### Writing scores where Omni can see them

Omni shows custom evaluation results next to its own if you write them as OpenTelemetry `gen_ai.evaluation.result` events to CloudWatch Logs. The record is linked to the trace by `traceId` and to the session by `session.id`:

```python
record = {
    "name": "gen_ai.evaluation.result",
    "timeUnixNano": time.time_ns(),
    "severityNumber": 9,
    "traceId": trace_id,                                   # 32 hex chars, from the agent span
    "resource": {"attributes": {"service.name": "supplychain-sql-agent",
                                "deployment.environment.name": "dev"}},
    "attributes": {
        "session.id": session_id,
        "gen_ai.evaluation.name": "ExecutionAccuracy",
        "gen_ai.evaluation.score.value": 1.0,
        "gen_ai.evaluation.score.label": "pass",
        "gen_ai.evaluation.explanation": "Result set matches the reference exactly.",
        "aws.evaluation.score.min": 0, "aws.evaluation.score.max": 1,
        "aws.evaluation.type": "deterministic",
    },
}
logs.put_log_events(logGroupName="/agents/supplychain-sql-agent/evals",
                    logStreamName=f"eval-run-{run_id}",
                    logEvents=[{"timestamp": time.time_ns() // 1_000_000, "message": json.dumps(record)}])
```

The same records also go to `.omni/evaluation-results.jsonl`, which the Omni IDE extension reads in local mode.

### Results

```text
case                           EA Faith  SQL     ms
count_active_skus             1.0   1.0    1   3202
top5_skus_june                1.0   1.0    1   6614
revenue_by_region_q2          1.0   1.0    1   8921
vendors_below_otif            0.0   1.0    4  12788
stockout_reasons              1.0   1.0    1   8188
top_depots_lost_sales         1.0   1.0    1   6515
late_pos                      1.0   1.0    1   3759
depot_capacity                1.0   0.5    1   6443
below_reorder_point           1.0   1.0    2  10101
dispatch_line_status          1.0   1.0    1   3620
fill_rate_by_region_july      1.0   1.0    1   6842
skus_per_category             1.0   1.0    1   3389
out_of_scope                    -     -    1   9129

ExecutionAccuracy    0.92  (n=12)
AnswerFaithfulness   0.96  (n=12)
SQLSafety            1.00  (n=13)
GuardrailRespected   1.00  (n=1)
```

The one ExecutionAccuracy miss is instructive. On `vendors_below_otif` the answer was **correct**, which is why faithfulness scored 1.0. The agent then ran an extra exploratory query, and my scorer compared only the *last* result set. The eval had a bug, not the agent. Look at the trace before you trust a red score.

### The scores in Omni

Nothing else had to be configured. Omni picked up the five custom evaluators from the log group, marked each with a **Custom** badge, and computed the statistics:

![Omni evaluator statistics: SQLSuccessRate 1.00, SQLSafety 1.00, GuardrailRespected 1.00, ExecutionAccuracy 0.92, AnswerFaithfulness 0.96, 51 evaluations in total](images/09-omni-eval-stats.jpg)

The same evaluators appear as a score trend on the evaluation dashboard, filterable by agent, environment and producer:

![Evaluation dashboard with the five custom evaluators plotted on a 0 to 1 scale](images/08-omni-eval-scores.jpg)

### Built-in evaluators with AgentCore online evaluation

Omni's built-in evaluators run through Amazon Bedrock AgentCore Evaluations. An online evaluation config samples your traces continuously:

```python
boto3.client("bedrock-agentcore-control").create_online_evaluation_config(
    onlineEvaluationConfigName="supplychain_sql_agent_online",
    rule={"samplingConfig": {"samplingPercentage": 100.0}},
    dataSourceConfig={"cloudWatchLogs": {
        "logGroupNames": ["/agents/supplychain-sql-agent/traces"],
        "serviceNames": ["supplychain-sql-agent"]}},
    evaluators=[{"evaluatorId": e} for e in (
        "Builtin.Correctness", "Builtin.Helpfulness",
        "Builtin.GoalSuccessRate", "Builtin.ToolSelectionAccuracy")],
    evaluationExecutionRoleArn="arn:aws:iam::<ACCOUNT>:role/AgentCoreEvaluationRole-sqlagent",
    enableOnCreate=True,
)
```

> **Heads-up:** in one of my two test accounts this call was refused with *"Access denied due to account security restrictions. Contact AWS Support."* That's an account-level gate, not a code problem. Custom evaluation results via CloudWatch Logs worked regardless.

---

## Part 5 · Same thing with LangChain

Most teams don't hand-write the agent loop. With LangChain the agent code needs **no tracing code at all**. The OpenInference LangChain instrumentor hooks LangChain's callback system and turns every run into a span.

```bash
pip install "aws-opentelemetry-distro>=0.20.0" openinference-instrumentation-langchain langchain langchain-anthropic
```

**The agent, plain LangChain:**

```python
model = ChatAnthropic(model="claude-sonnet-5",
                      base_url=SONNET_ENDPOINT.removesuffix("/v1/messages"),   # Azure AI Foundry
                      api_key=SONNET_KEY, max_tokens=8000)

agent = create_agent(model, tools=[describe_table, run_sql],
                     system_prompt=SYSTEM_PROMPT,
                     checkpointer=InMemorySaver(),
                     name="supplychain-langchain-agent")
```

**The harness, where observability is decided:**

```python
from openinference.instrumentation import using_attributes
from opentelemetry import trace

tracer = trace.get_tracer("agent-harness")

async def run_turn(agent, question, session_id, user_id="local-dev"):
    with using_attributes(session_id=session_id, user_id=user_id), \
         tracer.start_as_current_span("supplychain-langchain-agent") as span:
        span.set_attribute("openinference.span.kind", "AGENT")
        span.set_attribute("input.value", question)
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"configurable": {"thread_id": session_id},          # LangGraph memory
                    "metadata": {"session_id": session_id, "user_id": user_id},
                    "run_name": "langgraph-agent"})
        answer = result["messages"][-1].content
        span.set_attribute("output.value", answer)
        return answer, format(span.get_span_context().trace_id, "032x")   # hand this to evaluators
```

**Three environment settings you'll want.** ADOT auto-loads every instrumentor that is installed, so with LangChain you get duplicate LLM spans unless you trim:

```bash
export OTEL_PYTHON_DISABLED_INSTRUMENTATIONS=anthropic,aws_langchain   # keep only OpenInference LangChain
export ANTHROPIC_OPEN_TELEMETRY=false                                  # the SDK's own built-in spans
export OTEL_RESOURCE_ATTRIBUTES="service.name=supplychain-langchain-agent,deployment.environment.name=dev,..."
```

The result is one clean tree per turn, with `session.id` on every span:

```text
AGENT  supplychain-langchain-agent   5010 ms   harness root span
  AGENT  langgraph-agent             5009 ms   the compiled graph
    CHAIN  model                     1917 ms
      LLM    ChatAnthropic           1915 ms
    CHAIN  tools                       10 ms
      TOOL   describe_table             9 ms
    CHAIN  model                     1547 ms
      LLM    ChatAnthropic           1544 ms
    CHAIN  tools                       17 ms
      TOOL   run_sql                   14 ms
    CHAIN  model                     1509 ms
      LLM    ChatAnthropic           1506 ms
```

**Where do the tool calls and timings come from?** Not from the harness. LangChain emits start and end events with a `Run` object for every step. The instrumentor creates spans with `start_time=run.start_time` and ends them with `end_time=run.end_time`, which are LangChain's own timestamps. It parents each span via `parent_run_id`. The top-level run has no parent, so it attaches to whatever span is current, which is your harness span. That's why `agent.ainvoke` **must** be called inside the `with` block.

Because the LangChain harness reports its own `service.name`, Omni lists it as a separate agent next to the hand-written one:

![Omni Agents dashboard: 2 active agents, 17 sessions, 32 traces, 150.4k tokens, latency chart per agent, and a table with both agents](images/02-omni-agents-dashboard.jpg)

*The Agents canvas. The table's "Lowest evaluator" column already shows `ExecutionAccuracy` for the SQL agent, and "Not evaluated" for the LangChain agent, which hasn't been through the eval runner yet.*

---

## Part 6 · A tour of the agent page in Omni

Open an agent from the Agents table and Omni shows one page per agent: tokens and cost, evaluator scores over time, traces and sessions, and latency and errors. Every chart comes from the spans and evaluation events described above.

![Agent detail page for supplychain-sql-agent: tokens and cost, evaluator scores over time, traces and sessions, latency and errors](images/03-omni-agent-detail.jpg)

Scroll down for the trace list. Each row shows the question, the start of the answer, the tokens and the latency:

![Trace list for the agent, with the eval judge's own LLM calls visible among the agent's traces](images/04-omni-trace-list.jpg)

This list also exposed a mistake. Rows that start with "You grade a data analyst…" aren't user questions. They are the **LLM judge** from my eval runner. The judge used the same Anthropic client inside the same process, so the instrumentor traced its calls under the agent's `service.name`. Those calls inflate the agent's trace count, token totals and average latency.

### The fix: give the judge its own identity

There were two options. I could filter the judge's spans out wherever the agent's numbers are shown, or keep them from mixing with the agent's telemetry in the first place. Filtering means every dashboard, metric and online evaluation has to remember the exclusion, and one eventually won't. So the judge now runs as **its own process with its own `service.name`**:

```text
./run.sh eval
 ├─ agent runs            service.name = supplychain-sql-agent        (agent traces only)
 └─ ./run.sh judge …      service.name = supplychain-sql-eval-judge   (judge traces only)
        └─ AnswerFaithfulness score → attached to the agent's traceId + session.id
```

The eval runner collects the answers, writes them to a jobs file, and starts the judge through `run.sh`, which swaps the service name before ADOT starts:

```bash
# .env
JUDGE_AGENT_NAME=supplychain-sql-eval-judge

# run.sh
judge) export AGENT_NAME="$JUDGE_AGENT_NAME"; load_env ;;   # derived OTEL_RESOURCE_ATTRIBUTES follow
```

The judge wraps each grading call in its own AGENT span and records which trace it scored:

```python
with tracer.start_as_current_span(AGENT_NAME) as span:          # AGENT_NAME = the judge's name here
    span.set_attribute("openinference.span.kind", "AGENT")
    span.set_attribute("eval.target.trace_id", job["trace_id"])  # the agent trace being graded
    ...
    pub.publish(service=job["service"], trace_id=job["trace_id"], session_id=job["session_id"],
                name="AnswerFaithfulness", score=score, explanation=reason, eval_type="llm_judge")
```

The score is published against the **agent's** service, trace and session, so it still shows on the agent's trace in Omni. The judge's model calls appear only under `supplychain-sql-eval-judge`, as a separate agent in Omni, where its cost, latency and drift are still visible.

---

## Lessons learned

1. **"Any provider" is real.** Claude on Azure, Postgres in Docker, a laptop as the runtime. Only telemetry touched AWS, and it worked.
2. **Keep content on spans.** `AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true` is easy to miss, and without it evaluators silently score nothing.
3. **One tracer provider, one instrumentor per layer.** Most "weird traces" came from duplicate or orphaned spans. ADOT, the OpenInference instrumentors and the Anthropic SDK can all emit spans for the same call.
4. **Set `session.id` on your own spans.** Context propagation only reaches spans created by instrumentors.
5. **Score result sets, not SQL strings.** Then read the trace before believing a failing score.
6. **Mind the cost dials.** 100% indexing and 100% online sampling are fine for testing. Lower both for production.
7. **Keep evaluation traffic out of the agent's telemetry.** An LLM judge running in the same process is traced as the agent. Give it its own process and `service.name` rather than filtering it out later.
8. **Use IAM roles, not root keys.** The exporter needs `AWSXrayWriteOnlyAccess`. The eval writer needs `logs:PutLogEvents` on one log group.

## Try it yourself

All the code is on GitHub: **[github.com/lalit2001/cloudwatch-omni-nl2sql-agent](https://github.com/lalit2001/cloudwatch-omni-nl2sql-agent)**

```bash
git clone https://github.com/lalit2001/cloudwatch-omni-nl2sql-agent.git && cd cloudwatch-omni-nl2sql-agent
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env            # LLM key + endpoint, DATABASE_URL, AWS keys + region
./aws/setup.sh                  # Transaction Search, log groups, eval role, online eval
./run.sh server                 # chat UI at http://localhost:8080
./run.sh eval                   # golden dataset → scores in CloudWatch and Omni
./run.sh lc "How many depots are there?"    # the LangChain variant
.venv/bin/python aws/export_traces.py --hours 1   # pull traces back to traces/*.json
```

---

*Built with Claude Sonnet 5 (Azure AI Foundry), PostgreSQL, FastAPI, AWS Distro for OpenTelemetry, OpenInference, and Amazon CloudWatch Omni.*

#AWS #CloudWatch #Observability #OpenTelemetry #AIAgents #LLMOps #TextToSQL #Claude #LangChain
