"""API tests through FastAPI's TestClient: real SQLite file, fake embedder, fake or no LLM."""
import pytest
from fastapi.testclient import TestClient

from careerlens import api, db, embed
from careerlens.refresh import refresh
from test_agent import FakeClient, final
from test_search import POSTS, FakeEmbedder


@pytest.fixture
def path(tmp_path):
    p = str(tmp_path / "t.db")
    c = db.connect(p)
    db.init_db(c)
    refresh(c, {"t1": POSTS})
    embed.index_embeddings(c, FakeEmbedder())
    c.close()
    return p


def make(path, client=None):
    return TestClient(api.create_app(path, FakeEmbedder(), client))


def test_health_reports_mode_and_job_count(path):
    assert make(path).get("/health").json() == {"status": "ok", "mode": "search_only", "active_jobs": 4}
    assert make(path, FakeClient()).get("/health").json()["mode"] == "llm"


def test_chat_search_only_creates_a_session_and_remembers(path):
    c = make(path)
    r = c.post("/chat", json={"message": "rust kernels berlin"}).json()
    assert r["mode"] == "search_only" and r["jobs"][0]["title"] == "Systems Engineer"
    again = c.post("/chat", json={"message": "and london?", "session_id": r["session_id"]}).json()
    assert again["session_id"] == r["session_id"]
    hist = c.get(f"/sessions/{r['session_id']}").json()
    assert [m["role"] for m in hist["messages"]] == ["user", "assistant", "user", "assistant"]


def test_chat_with_llm(path):
    c = make(path, FakeClient(final("Nothing matches.", [])))
    r = c.post("/chat", json={"message": "underwater basket weaving"}).json()
    assert r["mode"] == "llm" and r["summary"] == "Nothing matches." and r["jobs"] == []


def test_input_validation(path):
    c = make(path)
    assert c.post("/chat", json={"message": ""}).status_code == 422
    assert c.post("/chat", json={"message": "x" * 2001}).status_code == 422
    assert c.post("/chat", json={"message": "hi", "session_id": "not-a-uuid"}).status_code == 422
    assert c.get("/sessions/not-a-uuid").status_code == 422
    assert c.get("/search").status_code == 422


def test_search_endpoint_filters(path):
    r = make(path).get("/search", params={"q": "engineer", "remote": "false"}).json()
    assert [j["title"] for j in r["jobs"]] == ["Systems Engineer"]


def test_daily_llm_budget_falls_back_to_search(path, monkeypatch):
    monkeypatch.setenv("CAREERLENS_DAILY_LLM_CHATS", "1")
    c = make(path, FakeClient(final("first", [])))
    assert c.post("/chat", json={"message": "python"}).json()["mode"] == "llm"
    second = c.post("/chat", json={"message": "python"}).json()
    assert second["mode"] == "search_only" and "budget" in second["note"]


def test_chat_page_and_assets_are_served(path):
    c = make(path)
    page = c.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "Content-Security-Policy" in page.text and "<script>" not in page.text  # no inline script
    assert c.get("/static/app.js").status_code == 200 and c.get("/static/style.css").status_code == 200


def test_chat_returns_the_saved_profile(path):
    from test_agent import tool_use
    c = make(path, FakeClient(tool_use("update_profile", {"fields": {"skills": ["go"]}}), final("Saved.", [])))
    assert c.post("/chat", json={"message": "I know Go"}).json()["profile"] == {"skills": ["go"]}
