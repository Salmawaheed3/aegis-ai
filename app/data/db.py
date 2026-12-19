"""Relational metadata store (SQLite for the MVP; PostgreSQL in production).

A new connection per operation keeps it safe across FastAPI worker threads."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from app.core.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    query TEXT NOT NULL,
    status TEXT NOT NULL,          -- queued|running|pending_approval|completed|rejected|failed
    result_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    action TEXT NOT NULL,
    action_version TEXT NOT NULL,  -- hash of the exact content being approved
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,          -- pending|approved|rejected
    reviewer_id TEXT,
    comment TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE TABLE IF NOT EXISTS audit_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    request_id TEXT,
    actor TEXT NOT NULL,
    component TEXT NOT NULL,
    event_type TEXT NOT NULL,
    data_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL
);
-- Append-only enforcement at the storage layer: audit rows cannot be changed or removed.
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_events
BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_events
BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(get_settings().db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as c:
        c.executescript(SCHEMA)


# ---------- requests ----------
def create_request(user_id: str, query: str) -> str:
    rid = new_id("req")
    ts = now_iso()
    with connect() as c:
        c.execute(
            "INSERT INTO requests (id,user_id,query,status,created_at,updated_at) VALUES (?,?,?,?,?,?)",
            (rid, user_id, query, "queued", ts, ts),
        )
    return rid


def update_request(rid: str, *, status: str, result: Any | None = None, error: str | None = None) -> None:
    with connect() as c:
        c.execute(
            "UPDATE requests SET status=?, result_json=COALESCE(?, result_json), error=?, updated_at=? WHERE id=?",
            (status, json.dumps(result, ensure_ascii=False) if result is not None else None, error, now_iso(), rid),
        )


def get_request(rid: str) -> dict | None:
    with connect() as c:
        row = c.execute("SELECT * FROM requests WHERE id=?", (rid,)).fetchone()
    return _request_row(row) if row else None


def list_requests(user_id: str | None = None, limit: int = 50) -> list[dict]:
    with connect() as c:
        if user_id:
            rows = c.execute("SELECT * FROM requests WHERE user_id=? ORDER BY created_at DESC LIMIT ?", (user_id, limit)).fetchall()
        else:
            rows = c.execute("SELECT * FROM requests ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [_request_row(r) for r in rows]


def _request_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["result"] = json.loads(d.pop("result_json")) if d.get("result_json") else None
    return d


# ---------- approvals ----------
def create_approval(request_id: str, action: str, action_version: str, payload: dict) -> str:
    aid = new_id("apr")
    with connect() as c:
        c.execute(
            "INSERT INTO approvals (id,request_id,action,action_version,payload_json,status,created_at) VALUES (?,?,?,?,?,?,?)",
            (aid, request_id, action, action_version, json.dumps(payload, ensure_ascii=False), "pending", now_iso()),
        )
    return aid


def get_pending_approval(request_id: str) -> dict | None:
    with connect() as c:
        row = c.execute(
            "SELECT * FROM approvals WHERE request_id=? AND status='pending' ORDER BY created_at DESC LIMIT 1", (request_id,)
        ).fetchone()
    return _approval_row(row) if row else None


def list_approvals(status: str | None = None) -> list[dict]:
    with connect() as c:
        if status:
            rows = c.execute("SELECT * FROM approvals WHERE status=? ORDER BY created_at DESC", (status,)).fetchall()
        else:
            rows = c.execute("SELECT * FROM approvals ORDER BY created_at DESC").fetchall()
    return [_approval_row(r) for r in rows]


def decide_approval(approval_id: str, *, status: str, reviewer_id: str, comment: str | None) -> None:
    with connect() as c:
        cur = c.execute(
            "UPDATE approvals SET status=?, reviewer_id=?, comment=?, decided_at=? WHERE id=? AND status='pending'",
            (status, reviewer_id, comment, now_iso(), approval_id),
        )
        if cur.rowcount != 1:
            raise ValueError("approval is not pending")


def _approval_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["payload"] = json.loads(d.pop("payload_json"))
    return d


def fail_interrupted_requests() -> int:
    """On startup: requests left 'queued'/'running' by a previous process can never finish; mark them failed.
    ('pending_approval' is kept: its state is checkpointed and it resumes when a reviewer decides.)"""
    with connect() as c:
        cur = c.execute(
            "UPDATE requests SET status='failed', error='interrupted by server restart', updated_at=? "
            "WHERE status IN ('queued','running')", (now_iso(),))
        return cur.rowcount
