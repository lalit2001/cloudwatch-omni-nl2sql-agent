"""NL-to-SQL agent for the supplychain database.

LLM: Claude on Azure AI Foundry (via the Anthropic SDK's AnthropicFoundry client).
AWS: used only for observability (traces -> CloudWatch / Omni) and evaluation.

Span layout (what CloudWatch Omni reads):
  supplychain-sql-agent        AGENT  input.value / output.value / session.id
    ├─ Messages.create          LLM    (auto, OpenInference Anthropic instrumentor)
    ├─ describe_table           TOOL
    ├─ run_sql                  TOOL
    └─ ...
"""
import json
import time
import uuid
from dataclasses import dataclass, field

import anthropic
from openinference.instrumentation import using_session
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry.trace import Status, StatusCode

from . import db
from .config import AGENT_NAME, LLM_BASE_URL, LLM_KEY, LLM_MODEL, MAX_AGENT_TURNS
from .tracing import init_tracing, tracer

init_tracing()  # must run before the client is created

client = anthropic.AsyncAnthropicFoundry(api_key=LLM_KEY, base_url=LLM_BASE_URL)

TOOLS = [
    {
        "name": "describe_table",
        "description": (
            "Inspect one table: columns with types, row count, 3 sample rows, and the distinct "
            "values of low-cardinality text columns (status codes, regions, types). Use it before "
            "filtering on a text column so you use the exact stored values."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"table": {"type": "string", "description": "Table name, e.g. sales_actuals"}},
            "required": ["table"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_sql",
        "description": (
            "Execute ONE read-only PostgreSQL SELECT/WITH query against the supplychain database "
            "and return columns and rows (max 200 rows). Writes and DDL are rejected. On an error, "
            "read the message, fix the query and call again."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A single PostgreSQL SELECT or WITH query."},
                "purpose": {"type": "string", "description": "One line: what this query answers."},
            },
            "required": ["sql", "purpose"],
            "additionalProperties": False,
        },
    },
]

SYSTEM_TEMPLATE = """You are a supply-chain data analyst for an FMCG company. You answer questions by \
querying a PostgreSQL database with the run_sql tool.

Database schema (public):
{schema}

Domain notes:
- Locations: depots/CFAs are in depot_master; plants in plant_master. Tables with location_type + \
location_id (inventory_snapshots, sku_norms, stockout_log, stock_transfers) use location_type 'Depot' \
or 'Plant' and point to depot_id / plant_id.
- sales_actuals: quantity_cases = volume, quantity_value = revenue.
- Fill rate = delivered_qty / ordered_qty on dispatch_orders. OTIF lives in vendor_performance.otif_pct; \
the vendor target is vendor_master.target_otif_pct.
- Date ranges: use half-open ranges (>= start AND < end). Data covers 2026.

How to work:
1. If you are unsure of exact text values (statuses, regions, codes), call describe_table first.
2. Write one precise query that directly answers the question. Prefer aggregation in SQL over \
fetching raw rows.
3. If a query fails or returns something unexpected, fix it and retry.
4. Answer in plain language with the key numbers, then show the final SQL you relied on in a ```sql \
block. Never invent numbers that did not come from a query result. If the data cannot answer the \
question, say so."""

_schema_cache: str | None = None


async def _system_prompt() -> str:
    global _schema_cache
    if _schema_cache is None:
        _schema_cache = await db.schema_overview()
    return SYSTEM_TEMPLATE.format(schema=_schema_cache)


@dataclass
class AgentResult:
    question: str
    answer: str
    session_id: str
    trace_id: str
    sql_calls: list = field(default_factory=list)  # [{sql, ok, row_count, error}]
    final_sql: str | None = None
    final_result: dict | None = None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    error: str | None = None


async def _run_tool(name: str, args: dict, result: AgentResult) -> tuple[str, bool]:
    """Execute one tool inside a TOOL span. Returns (content, is_error)."""
    with tracer.start_as_current_span(name) as span:
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.TOOL.value)
        span.set_attribute(SpanAttributes.TOOL_NAME, name)
        span.set_attribute(SpanAttributes.SESSION_ID, result.session_id)  # using_session only reaches instrumentor spans
        span.set_attribute("gen_ai.operation.name", "execute_tool")
        span.set_attribute("gen_ai.tool.name", name)
        span.set_attribute(SpanAttributes.INPUT_VALUE, json.dumps(args))
        span.set_attribute(SpanAttributes.INPUT_MIME_TYPE, "application/json")
        try:
            if name == "describe_table":
                out = await db.describe_table(args["table"])
            elif name == "run_sql":
                span.set_attribute("db.system", "postgresql")
                span.set_attribute("db.query.text", args["sql"])
                out = await db.run_query(args["sql"])
                span.set_attribute("db.response.returned_rows", out["row_count"])
                result.sql_calls.append({"sql": args["sql"], "ok": True, "row_count": out["row_count"]})
                result.final_sql, result.final_result = args["sql"], out
            else:
                raise ValueError(f"Unknown tool {name}")
            content = json.dumps(out, default=str)
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, content[:20000])
            span.set_attribute(SpanAttributes.OUTPUT_MIME_TYPE, "application/json")
            return content, False
        except Exception as e:  # tool errors go back to the model so it can self-correct
            msg = f"{type(e).__name__}: {str(e).splitlines()[0][:500]}"
            if name == "run_sql":
                result.sql_calls.append({"sql": args.get("sql"), "ok": False, "error": msg})
            span.set_status(Status(StatusCode.ERROR, msg))
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, msg)
            return msg, True


async def ask(question: str, session_id: str | None = None, history: list | None = None) -> AgentResult:
    """Answer one question. Pass `history` (list of messages) for multi-turn sessions."""
    session_id = session_id or f"sess-{uuid.uuid4().hex[:12]}"
    t0 = time.perf_counter()
    with using_session(session_id), tracer.start_as_current_span(AGENT_NAME) as span:
        trace_id = format(span.get_span_context().trace_id, "032x")
        result = AgentResult(question=question, answer="", session_id=session_id, trace_id=trace_id)
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.AGENT.value)
        span.set_attribute(SpanAttributes.SESSION_ID, session_id)
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        span.set_attribute("gen_ai.agent.name", AGENT_NAME)
        span.set_attribute("gen_ai.request.model", LLM_MODEL)
        span.set_attribute(SpanAttributes.INPUT_VALUE, question)

        messages = list(history or []) + [{"role": "user", "content": question}]
        system = [{"type": "text", "text": await _system_prompt(), "cache_control": {"type": "ephemeral"}}]
        try:
            for turn in range(MAX_AGENT_TURNS):
                result.turns = turn + 1
                resp = await client.messages.create(
                    model=LLM_MODEL, max_tokens=8000, system=system, tools=TOOLS, messages=messages
                )
                result.input_tokens += resp.usage.input_tokens
                result.output_tokens += resp.usage.output_tokens
                messages.append({"role": "assistant", "content": resp.content})

                if resp.stop_reason == "refusal":
                    result.answer = "The model declined to answer this request."
                    break
                tool_uses = [b for b in resp.content if b.type == "tool_use"]
                if resp.stop_reason != "tool_use" or not tool_uses:
                    result.answer = "\n".join(b.text for b in resp.content if b.type == "text").strip()
                    break
                tool_results = []
                for tu in tool_uses:
                    content, is_err = await _run_tool(tu.name, tu.input, result)
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": tu.id, "content": content, "is_error": is_err}
                    )
                messages.append({"role": "user", "content": tool_results})
            else:
                result.answer = "Stopped: reached the maximum number of agent turns."
        except anthropic.APIError as e:
            result.error = f"{type(e).__name__}: {e}"
            result.answer = f"LLM error: {result.error}"
            span.set_status(Status(StatusCode.ERROR, result.error))

        result.latency_ms = int((time.perf_counter() - t0) * 1000)
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, result.answer)
        span.set_attribute("gen_ai.usage.input_tokens", result.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", result.output_tokens)
        span.set_attribute("agent.sql_calls", len(result.sql_calls))
        if result.final_sql:
            span.set_attribute("agent.final_sql", result.final_sql)
        result._messages = messages  # for multi-turn callers
        return result
