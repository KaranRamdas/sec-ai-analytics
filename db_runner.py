"""
Snowflake connection + read-only SQL executor.

Changes from the original:
    - retries on engine creation (network / transient auth issues)
    - statement timeout set at session level so a runaway query can't hang
      the app
    - forbidden-keyword list pulled from config (single source of truth)
    - better error messages that don't leak credentials
    - structured logging of query latency + row count
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from tenacity import retry, stop_after_attempt, wait_exponential

from config import (
    FORBIDDEN_SQL_KEYWORDS,
    SNOWFLAKE_CONNECT_RETRIES,
    SNOWFLAKE_STATEMENT_TIMEOUT_SECONDS,
)
from logger import get_logger, timed

log = get_logger(__name__)


_REQUIRED_ENV = (
    "SNOWFLAKE_ACCOUNT",
    "SNOWFLAKE_USER",
    "SNOWFLAKE_PASSWORD",
    "SNOWFLAKE_DATABASE",
    "SNOWFLAKE_SCHEMA",
    "SNOWFLAKE_WAREHOUSE",
    "SNOWFLAKE_ROLE",
)


class SnowflakeConfigError(RuntimeError):
    """Raised when required Snowflake env vars are missing."""


class ReadOnlySQLError(ValueError):
    """Raised when a caller tries to execute non-read-only SQL."""


def _snowflake_url() -> str:
    """
    Build a SQLAlchemy URL without calling snowflake.sqlalchemy's URL helper
    until the env is validated. This avoids ImportError during unit tests.
    """
    from snowflake.sqlalchemy import URL  # local import to keep tests light

    return URL(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        database=os.environ["SNOWFLAKE_DATABASE"],
        schema=os.environ["SNOWFLAKE_SCHEMA"],
        warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        role=os.environ["SNOWFLAKE_ROLE"],
    )


@retry(
    stop=stop_after_attempt(SNOWFLAKE_CONNECT_RETRIES),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def get_engine() -> Engine:
    load_dotenv()

    missing = [k for k in _REQUIRED_ENV if not os.getenv(k)]
    if missing:
        raise SnowflakeConfigError(
            f"Missing Snowflake environment variables: {missing}"
        )

    log.info("snowflake.connect.attempt", extra={"account": os.getenv("SNOWFLAKE_ACCOUNT")})

    engine = create_engine(
        _snowflake_url(),
        connect_args={
            "session_parameters": {
                "STATEMENT_TIMEOUT_IN_SECONDS": SNOWFLAKE_STATEMENT_TIMEOUT_SECONDS,
            }
        },
    )

    # Eagerly validate the connection so we fail fast at startup, not on the
    # user's first question.
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))

    log.info("snowflake.connect.ok")
    return engine


def validate_read_only_sql(sql: str) -> None:
    """
    Enforce that the SQL is a read-only SELECT/WITH statement. This is the
    final gate before any execution; the LLM tier also validates, but we do
    not trust validation layers above this one.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ReadOnlySQLError("SQL must be a non-empty string")

    stripped = sql.strip()
    upper = stripped.upper()

    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise ReadOnlySQLError("Only read-only SELECT/WITH SQL is allowed")

    for keyword in FORBIDDEN_SQL_KEYWORDS:
        if keyword in upper:
            raise ReadOnlySQLError(f"Forbidden SQL keyword detected: {keyword.strip()}")


def run_sql_to_df(sql: str, engine: Engine, *, label: Optional[str] = None) -> pd.DataFrame:
    validate_read_only_sql(sql)
    with timed("db.query", label=label or "adhoc", sql_len=len(sql)) as span:
        df = pd.read_sql_query(sql, engine)
        span["row_count"] = len(df)
        span["col_count"] = len(df.columns)
    return df
