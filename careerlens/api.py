"""HTTP API. Run: uvicorn --factory careerlens.api:create_app

No ANTHROPIC_API_KEY -> "search only" mode (no LLM); everything else works the same.
"""
import os
import uuid
from collections import Counter
from contextlib import closing
from datetime import date
from pathlib import Path as FsPath
from typing import Literal

import anthropic
from fastapi import FastAPI, Path, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import agent, db
from .embed import FastEmbedEmbedder

STATIC = FsPath(__file__).with_name("static")
SESSION_ID = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, pattern=SESSION_ID)


def create_app(db_path: str | None = None, embedder=None, client="auto") -> FastAPI:
    """client: an Anthropic-like object, None for search-only mode, or "auto" (real client iff ANTHROPIC_API_KEY is set)."""
    if client == "auto":
        client = anthropic.Anthropic() if os.environ.get("ANTHROPIC_API_KEY") else None
    embedder = embedder or FastEmbedEmbedder()  # loads the ONNX model on first use
    # Cost guard for a public demo that spends the owner's key; shortcut: per-process, resets on restart.
    daily_cap = int(os.environ.get("CAREERLENS_DAILY_LLM_CHATS", "200"))
    used: Counter = Counter()

    with closing(db.connect(db_path)) as conn:
        db.init_db(conn)

    app = FastAPI(title="CareerLens")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        with closing(db.connect(db_path)) as conn:
            jobs = conn.execute("SELECT COUNT(*) FROM jobs WHERE is_active = 1").fetchone()[0]
        return {"status": "ok", "mode": "llm" if client else "search_only", "active_jobs": jobs}

    @app.post("/chat")
    def chat(body: ChatIn):
        session_id = body.session_id or str(uuid.uuid4())
        llm = client
        today = date.today()
        if llm is not None and used[today] >= daily_cap:
            llm = None  # budget spent: still answer, just without the model
        with closing(db.connect(db_path)) as conn:
            result = agent.chat(conn, llm, embedder, session_id, body.message)
            result["profile"] = db.get_profile(conn, session_id)
        if llm is not None:
            used[today] += 1
        elif client is not None:
            result["note"] = "Daily AI budget used up; showing search results only."
        return {"session_id": session_id, **result}

    @app.get("/sessions/{session_id}")
    def session(session_id: str = Path(pattern=SESSION_ID)):
        with closing(db.connect(db_path)) as conn:
            return {"messages": db.get_history(conn, session_id, limit=200),
                    "profile": db.get_profile(conn, session_id)}

    @app.get("/search")
    def search_endpoint(q: str = Query(min_length=1, max_length=200), remote: bool | None = None,
                        seniority: Literal["intern", "junior", "senior"] | None = None,
                        location: str | None = Query(default=None, max_length=100)):
        filters = {k: v for k, v in {"remote": remote, "seniority": seniority, "location": location}.items()
                   if v is not None}
        with closing(db.connect(db_path)) as conn:
            return agent.search_only(conn, embedder, q, filters)

    return app

