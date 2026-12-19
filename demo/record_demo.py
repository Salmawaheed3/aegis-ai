"""Record the Aegis AI demo automatically (browser page only: no taskbar, desktop or notifications).

Drives the Streamlit UI with Playwright, records the page, and writes a timeline of scenes and
slow "wait" segments that edit_demo.py speeds up.

Prerequisites: API on :8000 and UI on :8501 running with the real models.
Usage:  python demo/record_demo.py
Output: demo/output/raw.webm + demo/output/timeline.json
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

from playwright.sync_api import Locator, Page, sync_playwright

UI = os.getenv("AEGIS_UI_URL", "http://127.0.0.1:8501")
OUT = Path(os.getenv("AEGIS_DEMO_OUT", Path(__file__).parent / "output"))
SIZE = {"width": 1440, "height": 900}
EXAMPLE = "Management report + publish (needs approval)"
WORKFLOW_TIMEOUT_MS = 25 * 60 * 1000

timeline: dict = {"captions": [], "waits": []}
t0 = 0.0


def now() -> float:
    return round(time.monotonic() - t0, 2)


def caption(text: str) -> None:
    """Start a new on-screen caption (shown until the next caption)."""
    timeline["captions"].append({"t": now(), "text": text})
    print(f"[{now():7.1f}s] {text}")


def pause(seconds: float) -> None:
    time.sleep(seconds)


def highlight(page: Page, loc: Locator) -> None:
    """Visible 'click' cue, since headless recordings have no mouse cursor."""
    loc.scroll_into_view_if_needed()
    loc.evaluate("""el => { const o = el.style.outline; el.style.outline = '3px solid #f59e0b';
                            el.style.outlineOffset = '2px'; setTimeout(() => el.style.outline = o, 900); }""")
    pause(0.9)


def click(page: Page, loc: Locator) -> None:
    highlight(page, loc)
    loc.click()
    pause(1.2)


def select(page: Page, label: str, option: str) -> None:
    box = page.locator('[data-testid="stSelectbox"]').filter(has_text=label).first
    click(page, box)
    opt = page.get_by_role("option", name=option, exact=True)
    highlight(page, opt)
    opt.click()
    pause(2)


def tab(page: Page, name: str) -> None:
    click(page, page.get_by_role("tab").filter(has_text=name).first)
    pause(1.5)


def wait_segment(label: str, fn) -> None:
    start = now()
    fn()
    timeline["waits"].append({"start": start, "end": now(), "label": label})
    print(f"[{now():7.1f}s] wait '{label}' took {now() - start:.0f}s")


def main() -> None:
    global t0
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport=SIZE, record_video_dir=str(OUT), record_video_size=SIZE,
                                  device_scale_factor=1)
        page = ctx.new_page()
        t0 = time.monotonic()

        # 1. Overview
        page.goto(UI)
        page.get_by_text("Enterprise Agent Workspace").wait_for(timeout=60000)
        pause(2)
        caption("Aegis AI - offline multi-agent platform, running 100% locally (qwen3:4b on CPU)")
        pause(4)
        caption("Agents are plug-ins: discovered from manifests with their tools, data scope and limits")
        tab(page, "Agents")
        pause(4)

        # 2. Analyst submits a request
        caption("1) Analyst Sara (clearance: internal) submits a request that ends with 'publish'")
        tab(page, "New request")
        select(page, "Start from an example", EXAMPLE)
        pause(2)
        click(page, page.get_by_role("button", name="Submit to agents"))
        page.get_by_text(re.compile(r"Agents working|awaiting human approval")).first.wait_for(timeout=60000)
        body = page.locator("section.main, [data-testid='stMain']").first.inner_text()
        request_id = re.search(r"req-[0-9a-f]{12}", body).group(0)
        timeline["request_id"] = request_id
        caption("2) Planner splits the task -> Research, Analysis, Creative agents run locally")
        pause(3)

        # 3. Slow part: agents on CPU (sped up in editing)
        wait_segment("Agents running on local CPU model", lambda: page.get_by_text("Draft is awaiting human approval").filter(visible=True)
                     .first.wait_for(timeout=WORKFLOW_TIMEOUT_MS))
        pause(1)

        # 4. Results
        caption("3) Workflow PAUSED: publishing is a protected action and needs human approval")
        page.mouse.wheel(0, 500)
        pause(5)
        caption("Report draft: figures computed by pandas, the model only interprets them")
        page.mouse.wheel(0, 900)
        pause(5)
        caption("Plan and agents: status, advisory confidence and duration per agent")
        tab(page, "Plan & agents")
        pause(5)
        caption("Sources: every finding is traceable to a classified document")
        tab(page, "Sources")
        pause(4)
        tab(page, "Warnings")
        pause(2)

        # 5. Manager approves
        caption("4) Switch to Omar (Sales Manager, approver). Requesters cannot approve their own work")
        page.mouse.wheel(0, -3000)
        select(page, "Signed in as", "Omar (Sales Manager)")
        tab(page, "Approvals")
        pause(3)
        card = (page.locator('[data-testid="stVerticalBlock"]').filter(has_text=request_id)
                .filter(has=page.get_by_role("button", name="Approve")).last)   # innermost block = the card
        caption("Reviewer sees the exact draft, its evidence and warnings; the decision is bound to this version")
        card.scroll_into_view_if_needed()
        page.mouse.wheel(0, 400)
        pause(5)
        comment = card.get_by_label("Reviewer comment")
        highlight(page, comment)
        comment.fill("Reviewed figures against the dataset. Approved for management.")
        comment.press("Enter")
        pause(1.5)
        caption("5) Approve -> the workflow resumes from its checkpoint and executes the action")
        click(page, card.get_by_role("button", name="Approve"))
        pause(4)

        # 6. Completed result
        tab(page, "Requests")
        select(page, "Open request", request_id)
        wait_segment("Workflow resuming", lambda: page.get_by_text("executed after approval").filter(visible=True).first
                     .wait_for(timeout=120000))
        caption("Completed: the report was published only after approval")
        page.get_by_text("executed after approval").filter(visible=True).first.scroll_into_view_if_needed()
        pause(5)

        # 7. Audit
        caption("6) Audit: every node, model call, tool call and decision is recorded")
        page.mouse.wheel(0, -3000)
        tab(page, "Audit")
        pause(5)
        caption("Tamper-evident: each event is hash-chained to the previous one")
        click(page, page.get_by_role("button", name="Verify hash chain"))
        page.get_by_text("Audit chain intact").filter(visible=True).first.wait_for(timeout=30000)
        pause(5)
        caption("Aegis AI - governed, auditable, human-in-the-loop AI, fully offline")
        pause(4)
        timeline["end"] = now()

        video = page.video
        ctx.close()
        browser.close()
        Path(video.path()).rename(OUT / "raw.webm")

    (OUT / "timeline.json").write_text(json.dumps(timeline, indent=2))
    print(f"\nSaved {OUT / 'raw.webm'} and timeline.json")


if __name__ == "__main__":
    main()
