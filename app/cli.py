"""Ask the agent from the terminal: python -m app.cli "your question" """
import asyncio
import sys

from . import db
from .agent import ask


async def main():
    q = " ".join(sys.argv[1:]) or "Which 5 SKUs sold the most cases in June 2026?"
    r = await ask(q)
    print(r.answer)
    await db.engine().dispose()
    print(f"\n[session={r.session_id} trace={r.trace_id} sql_calls={len(r.sql_calls)} "
          f"tokens={r.input_tokens}/{r.output_tokens} {r.latency_ms}ms]")


if __name__ == "__main__":
    asyncio.run(main())
