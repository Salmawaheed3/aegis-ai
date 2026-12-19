"""Append-only, hash-chained audit log (ADR-005, Section 10.3).

Each event stores the hash of the previous event, so any modification of history
breaks the chain and is detected by verify_chain(). SQLite triggers additionally block UPDATE/DELETE."""
from __future__ import annotations

import hashlib
import json
import threading
from typing import Any

from app.core.context import actor_var, request_id_var
from app.data.db import connect, now_iso

GENESIS = "0" * 64
_lock = threading.Lock()


def _hash(prev_hash: str, ts: str, request_id: str | None, actor: str, component: str, event_type: str, data_json: str) -> str:
    material = "|".join([prev_hash, ts, request_id or "", actor, component, event_type, data_json])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def record(component: str, event_type: str, data: dict[str, Any] | None = None, *,
           request_id: str | None = None, actor: str | None = None) -> None:
    """Record an audit event. Never put secrets or full sensitive documents in `data`."""
    request_id = request_id or request_id_var.get()
    actor = actor or actor_var.get()
    data_json = json.dumps(data or {}, ensure_ascii=False, sort_keys=True, default=str)
    ts = now_iso()
    with _lock, connect() as c:
        row = c.execute("SELECT hash FROM audit_events ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row["hash"] if row else GENESIS
        h = _hash(prev, ts, request_id, actor, component, event_type, data_json)
        c.execute(
            "INSERT INTO audit_events (ts,request_id,actor,component,event_type,data_json,prev_hash,hash) VALUES (?,?,?,?,?,?,?,?)",
            (ts, request_id, actor, component, event_type, data_json, prev, h),
        )


def events_for(request_id: str) -> list[dict]:
    with connect() as c:
        rows = c.execute("SELECT * FROM audit_events WHERE request_id=? ORDER BY seq", (request_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["data"] = json.loads(d.pop("data_json"))
        out.append(d)
    return out


def verify_chain() -> dict[str, Any]:
    with connect() as c:
        rows = c.execute("SELECT * FROM audit_events ORDER BY seq").fetchall()
    prev = GENESIS
    for r in rows:
        expected = _hash(prev, r["ts"], r["request_id"], r["actor"], r["component"], r["event_type"], r["data_json"])
        if r["prev_hash"] != prev or r["hash"] != expected:
            return {"valid": False, "events_checked": r["seq"], "broken_at_seq": r["seq"]}
        prev = r["hash"]
    return {"valid": True, "events_checked": len(rows)}
