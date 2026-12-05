import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
for _blank in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
    if not os.environ.get(_blank):
        os.environ.pop(_blank, None)

LLM_BASE_URL = os.environ["SONNET_ENDPOINT"].removesuffix("/v1/messages").rstrip("/")
LLM_KEY = os.environ["SONNET_KEY"]
LLM_MODEL = os.environ.get("DEPLOYMENT", "claude-sonnet-5")

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+asyncpg://postgres:postgres@postgres:5432/supplychain-db"
)
MAX_ROWS = int(os.environ.get("SQL_MAX_ROWS", "200"))
STATEMENT_TIMEOUT_MS = int(os.environ.get("SQL_TIMEOUT_MS", "15000"))
MAX_AGENT_TURNS = int(os.environ.get("MAX_AGENT_TURNS", "10"))

AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
AGENT_NAME = os.environ.get("AGENT_NAME", "supplychain-sql-agent")
AGENT_ENV = os.environ.get("AGENT_ENV", "dev")
EVAL_LOG_GROUP = os.environ.get("EVAL_LOG_GROUP", f"/agents/{AGENT_NAME}/evals")
