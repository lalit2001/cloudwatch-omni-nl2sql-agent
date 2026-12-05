"""Read-only async access to the supplychain Postgres database."""
import datetime as dt
import decimal
import re

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from .config import DATABASE_URL, MAX_ROWS, STATEMENT_TIMEOUT_MS

_engine: AsyncEngine | None = None
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|copy|vacuum|call|do|merge|comment|lock)\b",
    re.I,
)


def engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = create_async_engine(DATABASE_URL, pool_size=5, pool_pre_ping=True)
    return _engine


def _jsonable(v):
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    return v


def check_sql(sql: str) -> str | None:
    """Return an error message if the SQL is not a single read-only statement."""
    stripped = sql.strip().rstrip(";")
    if ";" in stripped:
        return "Only one statement is allowed."
    if not re.match(r"^\s*(select|with)\b", stripped, re.I):
        return "Only SELECT / WITH queries are allowed."
    if _FORBIDDEN.search(re.sub(r"'[^']*'", "''", stripped)):
        return "Query contains a write/DDL keyword; only read-only queries are allowed."
    return None


async def run_query(sql: str, max_rows: int = MAX_ROWS) -> dict:
    """Execute a read-only query. Returns {columns, rows, row_count, truncated}."""
    err = check_sql(sql)
    if err:
        raise ValueError(err)
    async with engine().connect() as conn:
        async with conn.begin():
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            await conn.execute(text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}"))
            result = await conn.execute(text(sql.strip().rstrip(";")))
            cols = list(result.keys())
            rows = result.fetchmany(max_rows + 1)
    truncated = len(rows) > max_rows
    rows = [[_jsonable(v) for v in r] for r in rows[:max_rows]]
    return {"columns": cols, "rows": rows, "row_count": len(rows), "truncated": truncated}


async def schema_overview() -> str:
    """Compact `table(col type, ...)` listing of the public schema."""
    q = """
    SELECT table_name, string_agg(column_name || ' ' || data_type, ', ' ORDER BY ordinal_position)
    FROM information_schema.columns WHERE table_schema = 'public'
    GROUP BY table_name ORDER BY table_name
    """
    async with engine().connect() as conn:
        rows = (await conn.execute(text(q))).fetchall()
    return "\n".join(f"- {t}({cols})" for t, cols in rows)


async def describe_table(table: str) -> dict:
    """Columns, row count, 3 sample rows and distinct values of low-cardinality text columns."""
    if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
        raise ValueError("Invalid table name.")
    async with engine().connect() as conn:
        cols = (
            await conn.execute(
                text(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_schema='public' AND table_name=:t ORDER BY ordinal_position"
                ),
                {"t": table},
            )
        ).fetchall()
        if not cols:
            raise ValueError(f"Table '{table}' does not exist.")
        count = (await conn.execute(text(f'SELECT count(*) FROM "{table}"'))).scalar()
        sample = (await conn.execute(text(f'SELECT * FROM "{table}" LIMIT 3'))).fetchall()
        categorical = {}
        for name, dtype in cols:
            if dtype in ("character varying", "character", "text"):
                vals = (
                    await conn.execute(
                        text(f'SELECT DISTINCT "{name}" FROM "{table}" LIMIT 21')
                    )
                ).scalars().all()
                if len(vals) <= 20:
                    categorical[name] = vals
    return {
        "table": table,
        "row_count": count,
        "columns": [{"name": n, "type": t} for n, t in cols],
        "sample_rows": [[_jsonable(v) for v in r] for r in sample],
        "categorical_values": categorical,
    }
