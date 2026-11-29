from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from chat_agent import chat_with_coach
from dash_cache import get_dashboard_data, is_cached
from data_access import load_customers

import threading
from contextlib import asynccontextmanager

from chat_agent import chat_with_coach, warm_up


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="NBE Agentic Coach - Coordinator API", lifespan=lifespan)


app = FastAPI(title="NBE Agentic Coach - Coordinator API")
HERE = Path(__file__).resolve().parent



class ChatMessage(BaseModel):
    text: str


@app.get("/")
def demo_page():
    return FileResponse(HERE / "demo.html")


@app.get("/health")
def health_check():
    return {"status": "Coordinator is running"}


@app.get("/customers")
def customers():
    df = load_customers()
    return [{"customer_id": r.customer_id, "name": r.name, "cached": is_cached(r.customer_id)}
            for r in df.itertuples()]


@app.get("/dashboard/{customer_id}")
def get_dashboard(customer_id: str, refresh: bool = False):
    result = get_dashboard_data(customer_id, refresh)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@app.post("/chat/{customer_id}")
def chat(customer_id: str, message: ChatMessage):
    return chat_with_coach(customer_id, message.text)
