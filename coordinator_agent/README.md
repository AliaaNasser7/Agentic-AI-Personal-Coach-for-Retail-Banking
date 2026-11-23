# Coordinator Agent

Single entry point of the Agentic AI Personal Coach. For one customer it runs the four
specialist agents, merges their results, explains the gap between agents, caches the
result, and serves the dashboard and the coach chat.

## Status

| Agent | Owner | Status |
|---|---|---|
| Spending | Aliaa Nasser | Integrated |
| Goals | Aya Gamal | Integrated |
| Simulation | Alaa Mohsen | Integrated |
| Recommendation | Ahlam Mohammed | Integrated |
| Coordinator, chat, dashboard | Ahella Bassem | Done |

## Files

| File | Purpose |
|---|---|
| `main.py` | FastAPI app and endpoints |
| `orchestrator.py` | Runs the agents in order and builds the dashboard result |
| `agent_stubs.py` | Imports each real agent and handles its failures (name is historical) |
| `reconcile.py` | Explains why Goals and Simulation show different gap numbers |
| `dash_cache.py` | Per-customer cache in `cache/` (never committed) |
| `chat_agent.py` | Coach chat: direct answers, or one checked model call |
| `data_access.py`, `contracts.py` | Customer lookup, reference output shapes |
| `demo.html` | Dashboard page: 4 agent tabs and chat |

## Endpoints

`GET /` demo page, `GET /health`, `GET /customers`, `GET /dashboard/{id}` (`?refresh=true`
recalculates), `POST /chat/{id}` with body `{"text": "..."}`, `GET /docs`.

## Behaviour

- First load of a customer can take minutes (local models); later loads are instant from the cache.
- A failing agent only affects its own tab. A slow or rejected model text is replaced by a number-based fallback.
- Numbers are always calculated in code; model text is checked against the data.
- Display rules: at most one decimal, dates as `28 Jun 2026`.

## Setup (Windows)

```powershell
cd coordinator_agent
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
venv\Scripts\Activate.ps1
pip install pandas requests fastapi uvicorn scikit-learn==1.8.0 joblib
ollama pull llama3.2

$root = (Resolve-Path "..").Path
@($root, "$root\goals_agent", "$root\spending_agent") | Set-Content -Encoding ascii "venv\Lib\site-packages\nbe_project.pth"

uvicorn main:app --reload
```
Open http://127.0.0.1:8000/. The `.pth` file lives inside the venv, so each person creates it again.

## Repository rules

- One folder per agent, one shared `output/` folder, no data copies inside agent folders.
- Folder names are lowercase with underscores, except `Simulation_agent` (capital S), which the code imports by that name.
- Import `goal_agent` (the file), never `goals_agent` (the folder).

## Notes for owners

- **Aliaa (Spending):** default data paths should point to the root `output/`; `MODEL` is hardcoded; `call_llm` only catches `ConnectionError`.
- **Aya (Goals):** returns an error dict while Spending raises an exception (the Coordinator handles both); default data paths should point to the root `output/`.
- **Alaa (Simulation):** `narration.py` was changed in the integrated copy (number check, configurable timeout `SIMULATION_LLM_TIMEOUT`, default 150 s); `load_data` returns 4 values.
- **Ahlam (Recommendation):** receives `None` for any failed agent; needs `scikit-learn==1.8.0`; do not merge `scripts/local_demo.py`.

## Known issues

- Goals and Simulation define "gap" differently; `gap_explained` shows how they connect.
- Data ends on 28 Jun 2026, so projections start from that date.
- Agents run one after another, so the first load is slow.