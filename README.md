# Aegis AI: MVP

An offline enterprise multi-agent platform. This MVP implements the critical vertical slice of the
*Aegis AI Solution Architecture* document:

**request intake → orchestration → local model/tool use → structured agent outputs → validation → human approval → auditable response**

Everything runs locally: one small local LLM, one local embedding model, SQLite and ChromaDB. It needs no cloud API.

---

## 1. Hardware and models

| Item | Demo machine |
|---|---|
| CPU | Intel i5-8350U (4 cores, 8 threads) |
| RAM | 8 GB |
| GPU | None usable (Intel UHD 620). Inference runs on the CPU |

| Role | Model | Size |
|---|---|---|
| LLM: planner and all four agents | `qwen3:4b` (Q4) | ~2.5 GB |
| Embeddings | `qwen3-embedding:0.6b` | ~0.64 GB |

The MVP uses **one LLM with no model routing** (ADR-003). Agents still call the **Model Gateway** and never the
runtime directly, so routing or a bigger model can be added later through `config/settings.yaml` alone.

### Measured on this machine (qwen3:4b, CPU only)

| Measurement | Result |
|---|---|
| First model call (includes loading into RAM) | ~35 s |
| Short structured answer | ~9 s |
| Text generation speed | ~3.5 tokens/s |
| Embeddings | 8 texts in ~13.5 s (1024 dimensions) |
| Planner / Research / Analysis / Creative | ~75-100 s / ~105 s / ~150-180 s / ~250-300 s |
| Full report workflow (3 agents) | **~8-10 minutes** |

Settings tuned for this machine: `num_ctx 4096`, `num_predict 800` (caps answer length), thinking off,
600 s timeout per model call, one model call at a time.

Quality observed in real runs:
- The analysis numbers matched pandas exactly after percentage shares were added to the metrics tool.
- The number check flagged every wrong percentage in the first run.
- A comparison error ("Q2 highest" when Q3 was) got past the automated checks, which is why human approval is required before publishing.

## 2. Setup (Windows)

```powershell
# 1. Ollama (local model runtime)
#    Install from https://ollama.com/download, then:
setx OLLAMA_MAX_LOADED_MODELS 2
setx OLLAMA_NUM_PARALLEL 1
setx OLLAMA_CONTEXT_LENGTH 4096
# restart Ollama, then
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b

# 2. Python environment
cd D:\aegis-ai
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 3. Check the models and benchmark them on this machine
python -m scripts.check_models

# 4. Index the approved documents (local embeddings)
python -m scripts.ingest

# 5. Run the API
uvicorn app.main:app --port 8000
#    Swagger UI: http://127.0.0.1:8000/docs

# 6. Run the UI (second terminal, venv activated)
streamlit run ui/app.py
#    Opens http://127.0.0.1:8501 (local only, see .streamlit/config.toml)
```

After the models are downloaded, nothing needs internet access.

## 3. Demo

### Web UI (Streamlit)
`streamlit run ui/app.py` opens the workspace at http://localhost:8501. It's a thin client: it calls the API over HTTP
only, so it goes through the same RBAC, policy and audit checks as any other client.

| Tab | Who sees it | What it shows |
|---|---|---|
| New request | everyone | Example prompts, submit, live progress, then output, plan, agents, sources and warnings |
| Requests | everyone (analysts see only their own) | History and the full detail of any request |
| Approvals | manager, admin | Draft and evidence for review, with an approve or reject decision and a comment |
| Audit | manager, admin | Event timeline per request, model-call statistics, and a "Verify hash chain" button |
| Agents | everyone | Registered agent manifests: tools, data scope, limits |

Switch users in the sidebar. A good demo is: submit as **Sara (Analyst)**, switch to **Omar (Manager)**,
approve, then open **Audit** and click **Verify hash chain**.

### Terminal demo
With the API running, in a second terminal:

```powershell
python -m scripts.demo            # analyst submits → agents run → manager approves → report published
python -m scripts.demo --reject   # same, but the manager rejects: the protected action never runs
```

On a CPU, a full three-agent workflow takes a few minutes. The API returns immediately (`202`), and the client polls for the status.

Demo users (prototype only; production would use enterprise SSO):

| API key | User | Role | Clearance | Can approve |
|---|---|---|---|---|
| `analyst-key` | Sara | analyst | internal | no |
| `manager-key` | Omar | manager | confidential | yes |
| `admin-key` | Admin | admin | confidential | yes (also re-ingests documents) |

What to show:
1. **Planning:** the model breaks the request into tasks for Research → Analysis → Creative. If its output is invalid, a rule-based fallback plan runs instead.
2. **Access control at retrieval:** `DOC-004` is *confidential*. The analyst's agents never receive it, and a manager's request can use it.
3. **Data integrity:** pandas computes the numbers, and the LLM only interprets them. Percentages that don't appear in the metrics are flagged, and research findings without a valid citation are dropped.
4. **Human approval:** "publish / send / share / distribute" triggers the `publish_report` protected action. The workflow **pauses** (LangGraph `interrupt` plus a SQLite checkpoint) until a different, authorized user decides. A requester can't approve their own request.
5. **Audit:** every node, model call, tool call and decision is recorded. `GET /audit/verify` checks the hash chain, and SQLite triggers block UPDATE and DELETE on the audit table.

### Recorded video demo
`demo/output/aegis_ai_demo.mp4` (~2.5 min) was produced automatically:

```powershell
pip install -r requirements-dev.txt; python -m playwright install chromium   # one-time
python demo/record_demo.py      # drives the UI in a browser and records only the page (no taskbar or desktop)
python demo/edit_demo.py        # speeds up slow agent waits, burns in captions, exports MP4
```

The editor shortens each long wait to about 8 s (`--target-wait-seconds`) and labels it with the speed-up and the real
elapsed time, so the video stays honest about CPU inference time.

## 4. API

| Method | Path | Purpose | Permission |
|---|---|---|---|
| GET | `/health` | Model runtime, required models, index size, agents | none |
| GET | `/agents` | Registered agent manifests | any user |
| POST | `/requests` | Submit a request (async, returns `request_id`) | `request:create` |
| GET | `/requests/{id}` | Status, plan, agent results, output, warnings, sources | owner or `request:read_all` |
| GET | `/approvals` | Pending approvals | `approval:decide` |
| POST | `/approvals/{request_id}` | `{"decision": "approved" or "rejected", "comment": "..."}` | `approval:decide` |
| GET | `/audit/{request_id}` | Audit trail for one request | `audit:read` |
| GET | `/audit/verify` | Verify the hash chain | `audit:read` |
| POST | `/admin/ingest` | Re-index documents | `admin:ingest` |

Send authentication as the header `X-API-Key: <key>`.

## 5. Code map

```
app/
  main.py                 FastAPI app (modular monolith, ADR-002), correlation-ID middleware
  api/                    endpoints, schemas, auth dependency
  orchestrator/
    graph.py              LangGraph workflow: validate → plan → route → execute → aggregate
                          → validate_output → [request_approval → human_review → execute_action] → finalize
    planner.py            model-proposed plan, platform-validated and bounded; rule-based fallback
    service.py            start or resume workflows (the API calls only this)
    state.py              shared workflow state (Section 8.1)
  agents/
    base.py               agent contract: AgentManifest, AgentContext, AgentResult (Section 6.2)
    registry.py           discovers agents from manifests/*.yaml
    research.py  analysis.py  information.py  creative.py
    manifests/            one YAML per agent: tools, data scope, timeout, retries
  models/
    gateway.py            Model Gateway: timeouts, schema validation, repair retry, concurrency limit, audit
    providers.py          OllamaProvider and FakeProvider (offline tests)
  tools/                  tool registry with per-agent allowlists; document_search; sales_metrics
  data/                   SQLite store, ChromaDB adapter, controlled ingestion
  governance/             auth/RBAC, policy, hash-chained audit
config/                   settings.yaml, users.yaml, policies.yaml
documents/                _catalog.yaml (approved files and classification), sample docs, sales_2026.csv
ui/app.py                 Streamlit UI (presentation layer, calls the API only)
scripts/                  check_models, ingest, demo, make_sample_data
tests/                    13 offline tests (FakeProvider, no Ollama needed)
```

## 6. Adding a new agent (no orchestrator change)

1. Create `app/agents/my_agent.py` with a class that extends `BaseAgent` and implements `execute(ctx) -> AgentResult`.
2. Create `app/agents/manifests/my_agent.yaml` (id, description, task types, `class_path`, allowed tools, data scope).
3. Restart the app. The registry loads the new agent, and the planner sees it in its list of available agents.

## 7. Tests

```powershell
python -m pytest -q
```

The tests run without Ollama, using a deterministic fake provider. They cover:
- registry loading
- tool allowlists
- clearance filtering at retrieval
- audit chain validity and append-only enforcement
- planner fallback and plan validation
- grounding checks and numeric checks
- the end-to-end workflow with approval (approved and rejected)
- RBAC, separation of duties, and blocked input patterns

## 8. MVP decisions and limits

| Decision | Reason |
|---|---|
| One model, no routing | 8 GB of RAM, CPU only. The gateway keeps routing a configuration change |
| Agents run one after another | A single CPU model would queue parallel calls anyway. The gateway's concurrency limit is 1 |
| Thinking mode off | Thinking on a CPU multiplies latency |
| Async requests (202 and polling) | Workflows take minutes on a CPU |
| "Publish" means writing to `runtime/published/` | A safe stand-in for a real distribution system |
| API keys and YAML roles | Production would use an enterprise IdP/SSO and a central policy engine |

Not built in the MVP (by design): SSO, PostgreSQL, Qdrant, a production web frontend (React), separate services, high availability, and image generation.
