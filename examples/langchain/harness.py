"""Agent harness: the code that runs the agent. This is where observability is wired.

What the harness is responsible for:
  1. Load config before anything else (.env, AWS creds for the exporter).
  2. Never create a TracerProvider. ADOT already registered one at startup.
  3. Give every conversation a session_id and pass it three ways:
       using_session(...)        -> OpenInference copies session.id onto every span
       config.metadata.session_id -> recorded on the LangChain root span
       config.configurable.thread_id -> LangGraph memory for multi-turn
  4. Name the run (run_name) so the AGENT span is recognisable in Omni.
  5. Read the trace id from the current span so eval results can be attached to it.
  6. Shut down cleanly so batched spans are flushed before the process exits.

Run:  ./run.sh lc                         interactive chat
      ./run.sh lc "How many depots are there?"
"""
import asyncio
import os
import sys
import uuid

import app.config  # noqa: F401  load .env first
from openinference.instrumentation import using_attributes
from opentelemetry import trace

from app import db
from examples.langchain.agent import build_agent

AGENT_NAME = os.environ.get("AGENT_NAME", "supplychain-langchain-agent")
tracer = trace.get_tracer("agent-harness")


async def run_turn(agent, question: str, session_id: str, user_id: str = "local-dev") -> dict:
    # One root span per turn, owned by the harness. LangChain's own spans nest under it,
    # so the trace id is known here and can be returned to callers or evaluators.
    with using_attributes(session_id=session_id, user_id=user_id, tags=["harness", "langchain"]), \
         tracer.start_as_current_span(AGENT_NAME) as span:
        span.set_attribute("openinference.span.kind", "AGENT")
        span.set_attribute("session.id", session_id)
        span.set_attribute("user.id", user_id)
        span.set_attribute("input.value", question)
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": question}]},
            config={
                "configurable": {"thread_id": session_id},
                "metadata": {"session_id": session_id, "user_id": user_id},
                "run_name": "langgraph-agent",
                "recursion_limit": 25,
            },
        )
        answer = result["messages"][-1].content
        if isinstance(answer, list):  # content blocks
            answer = "".join(b.get("text", "") for b in answer if isinstance(b, dict))
        span.set_attribute("output.value", answer)
        return {"answer": answer, "session_id": session_id,
                "trace_id": format(span.get_span_context().trace_id, "032x")}


async def main():
    agent = await build_agent(AGENT_NAME)
    session_id = f"lc-{uuid.uuid4().hex[:12]}"
    try:
        if len(sys.argv) > 1:
            r = await run_turn(agent, " ".join(sys.argv[1:]), session_id)
            print(r["answer"], f"\n\n[session={r['session_id']} trace={r['trace_id']}]")
            return
        print(f"session {session_id}. Empty line to quit.")
        while (q := input("\nyou> ").strip()):
            r = await run_turn(agent, q, session_id)
            print(f"\nagent> {r['answer']}\n[trace={r['trace_id']}]")
    finally:
        await db.engine().dispose()
        provider = trace.get_tracer_provider()
        if hasattr(provider, "force_flush"):
            provider.force_flush()  # ADOT also flushes at exit; this makes it explicit


if __name__ == "__main__":
    asyncio.run(main())
