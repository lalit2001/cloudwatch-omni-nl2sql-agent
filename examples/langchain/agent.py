"""The agent: plain LangChain 1.x code with no tracing code at all.

Tracing is added from the outside by the harness and run.sh:
  * ADOT (opentelemetry-instrument) owns the tracer provider and exporter
  * openinference-instrumentation-langchain is auto-loaded and turns every
    agent / model / tool step into AGENT, LLM and TOOL spans
"""
import json
import os

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from app import db  # reuse the read-only Postgres layer

SYSTEM_PROMPT = """You are a supply-chain data analyst. Answer questions by querying the
PostgreSQL database with run_sql. Call describe_table first when you are unsure of exact
column values. Answer with the key numbers, then the final SQL in a ```sql block.
Never invent numbers. Never modify data.

Schema:
{schema}"""


@tool
async def describe_table(table: str) -> str:
    """Inspect one table: columns, row count, sample rows and distinct values of low-cardinality text columns."""
    return json.dumps(await db.describe_table(table), default=str)


@tool
async def run_sql(sql: str, purpose: str) -> str:
    """Run ONE read-only PostgreSQL SELECT/WITH query and return columns and rows (max 200).

    Args:
        sql: A single SELECT or WITH query.
        purpose: One line saying what this query answers.
    """
    try:
        return json.dumps(await db.run_query(sql), default=str)
    except Exception as e:  # return the error so the model can fix its SQL
        return f"ERROR {type(e).__name__}: {str(e).splitlines()[0][:400]}"


async def build_agent(name: str):
    model = ChatAnthropic(
        model=os.environ.get("DEPLOYMENT", "claude-sonnet-5"),
        base_url=os.environ["SONNET_ENDPOINT"].removesuffix("/v1/messages"),  # Azure AI Foundry
        api_key=os.environ["SONNET_KEY"],
        max_tokens=8000,
    )
    return create_agent(
        model,
        tools=[describe_table, run_sql],
        system_prompt=SYSTEM_PROMPT.format(schema=await db.schema_overview()),
        checkpointer=InMemorySaver(),  # keeps conversation history per thread_id
        name=name,                      # becomes the root span name
    )
