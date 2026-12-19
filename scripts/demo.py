"""End-to-end demo against the running API (Section 13 scenario).
Usage:  python -m scripts.demo            (report + approval flow)
        python -m scripts.demo --reject   (reviewer rejects)"""
import json
import sys
import time

import httpx

API = "http://127.0.0.1:8000"
ANALYST = {"X-API-Key": "analyst-key"}
MANAGER = {"X-API-Key": "manager-key"}
QUERY = ("Analyze the 2026 sales performance using the available company documents, identify key trends, "
         "and prepare a management report with recommendations, then publish it to management.")


def wait(rid: str, until: set[str]) -> dict:
    while True:
        r = httpx.get(f"{API}/requests/{rid}", headers=MANAGER, timeout=10).json()
        print(f"  status: {r['status']}")
        if r["status"] in until:
            return r
        time.sleep(5)


def main() -> None:
    reject = "--reject" in sys.argv
    print("Health:", json.dumps(httpx.get(f"{API}/health", timeout=10).json()["model"], indent=1))
    print(f"\n1) Analyst submits: {QUERY}")
    rid = httpx.post(f"{API}/requests", json={"query": QUERY}, headers=ANALYST, timeout=10).json()["request_id"]
    print(f"   request_id = {rid}")

    r = wait(rid, {"pending_approval", "completed", "failed", "rejected"})
    if r["status"] == "pending_approval":
        res = r["result"]
        print("\n2) Plan:", json.dumps(res["plan"], indent=1))
        print("   Warnings:", res["warnings"])
        print("\n--- DRAFT FOR REVIEW ---\n" + res["output"]["content"][:3000] + "\n------------------------")
        decision = "rejected" if reject else "approved"
        print(f"\n3) Manager decision: {decision}")
        httpx.post(f"{API}/approvals/{rid}", json={"decision": decision, "comment": "Reviewed in demo"},
                   headers=MANAGER, timeout=10).raise_for_status()
        r = wait(rid, {"completed", "failed", "rejected"})

    print("\nFinal status:", r["status"], "| action:", (r["result"] or {}).get("action_result"))
    trail = httpx.get(f"{API}/audit/{rid}", headers=MANAGER, timeout=10).json()
    print(f"\n4) Audit trail ({len(trail)} events):")
    for e in trail:
        print(f"   {e['ts']}  {e['actor']:<10} {e['component']:<14} {e['event_type']}")
    print("\n5) Audit chain:", httpx.get(f"{API}/audit/verify", headers=MANAGER, timeout=10).json())


if __name__ == "__main__":
    main()
