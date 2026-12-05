"""HTTP entry point (port 8080, the CloudWatch Omni IDE extension default).

GET  /               chat UI (app/static/index.html)
POST /invocations    {"prompt": "...", "session_id": "..."} -> answer, SQL, result rows, trace info
DELETE /sessions/{id}  forget a conversation
GET  /ping           health check
"""
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import LLM_MODEL, ask
from .config import AGENT_ENV, AGENT_NAME, AWS_REGION

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="supplychain-sql-agent")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_sessions: dict[str, list] = {}


class Invocation(BaseModel):
    prompt: str
    session_id: str | None = None


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/config")
async def config():
    return {"agent": AGENT_NAME, "env": AGENT_ENV, "model": LLM_MODEL, "region": AWS_REGION,
            "trace_log_group": os.environ.get("TRACE_LOG_GROUP", "")}


@app.post("/invocations")
async def invocations(req: Invocation):
    history = _sessions.get(req.session_id or "", [])
    r = await ask(req.prompt, session_id=req.session_id, history=history)
    _sessions[r.session_id] = r._messages
    res = r.final_result or {}
    return {
        "answer": r.answer,
        "session_id": r.session_id,
        "trace_id": r.trace_id,
        "sql": r.final_sql,
        "columns": res.get("columns", []),
        "rows": res.get("rows", [])[:50],
        "row_count": res.get("row_count", 0),
        "sql_calls": r.sql_calls,
        "turns": r.turns,
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "latency_ms": r.latency_ms,
        "error": r.error,
    }


@app.delete("/sessions/{session_id}")
async def reset(session_id: str):
    _sessions.pop(session_id, None)
    return {"ok": True}


@app.get("/ping")
async def ping():
    return {"status": "ok"}
