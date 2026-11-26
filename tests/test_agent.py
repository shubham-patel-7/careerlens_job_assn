"""Agent tests with a scripted fake LLM: no network, no API key. Jobs are the synthetic ones from test_search."""
import json
from types import SimpleNamespace as NS

import pytest

from careerlens import agent, db, embed, search
from careerlens.refresh import refresh
from test_search import POSTS, FakeEmbedder

SID = "11111111-1111-4111-8111-111111111111"


class FakeClient:
    """messages.create() returns the scripted responses in order and records every request."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []
        self.messages = self

    def create(self, **kw):
        self.calls.append(json.loads(json.dumps(kw, default=lambda o: getattr(o, "__dict__", str(o)))))
        return self.responses.pop(0)


def tool_use(name, args, id="tu_1"):
    return NS(stop_reason="tool_use", content=[NS(type="tool_use", id=id, name=name, input=args)])


def final(summary, picks):
    body = json.dumps({"summary": summary, "picks": [{"job_id": i, "reason": r} for i, r in picks]})
    return NS(stop_reason="end_turn", content=[NS(type="text", text=body)])


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.init_db(c)
    refresh(c, {"t1": POSTS})
    embed.index_embeddings(c, FakeEmbedder())
    return c


def job_id(conn, title):
    return next(j["id"] for j in search.get_jobs(conn, search.bm25(conn, title, limit=10)) if j["title"] == title)


def run(conn, client, text="python backend job"):
    return agent.chat(conn, client, FakeEmbedder(), SID, text)


def test_tool_loop_grounded_answer_and_persistence(conn):
    jid = job_id(conn, "Backend Intern")
    client = FakeClient(tool_use("search_jobs", {"query": "python backend", "filters": {"remote": True}}),
                        final("One good match.", [(jid, "Python and SQL, remote.")]))
    out = run(conn, client)
    assert out["mode"] == "llm" and out["dropped"] == []
    (job,) = out["jobs"]
    assert (job["company"], job["title"], job["reason"]) == ("PyCo", "Backend Intern", "Python and SQL, remote.")
    assert job["url"].startswith("https://news.ycombinator.com/item?id=")  # from the DB, not the model
    # second request carried the tool result back, all in one user message
    sent = client.calls[1]["messages"]
    assert sent[-1]["role"] == "user" and sent[-1]["content"][0]["type"] == "tool_result"
    assert [m["role"] for m in db.get_history(conn, SID)] == ["user", "assistant"]


def test_history_is_sent_on_the_next_turn(conn):
    run(conn, FakeClient(final("Nothing yet.", [])))
    client = FakeClient(final("Still nothing.", []))
    run(conn, client, "and in London?")
    roles = [m["role"] for m in client.calls[0]["messages"]]
    assert roles == ["user", "assistant", "user"]


def test_pick_not_returned_by_a_tool_is_dropped(conn):
    real = job_id(conn, "Backend Intern")
    out = run(conn, FakeClient(final("Made up.", [(9999, "Great fit."), (real, "Never searched for it.")])))
    assert out["jobs"] == []
    assert {d["job_id"] for d in out["dropped"]} == {9999, real}


def test_invented_salary_is_dropped_but_stated_one_is_kept(conn):
    conn.execute("UPDATE jobs SET description = description || ' Salary $120k.' WHERE title = 'Backend Intern'")
    a, b = job_id(conn, "Backend Intern"), job_id(conn, "Systems Engineer")
    client = FakeClient(tool_use("search_jobs", {"query": "engineer intern"}),
                        final("Two.", [(a, "Pays $120k."), (b, "Pays $200k.")]))
    out = run(conn, client)
    assert [j["id"] for j in out["jobs"]] == [a]
    assert out["dropped"] == [{"job_id": b, "why": "figure '$200k' not in post"}]


def test_update_profile_is_validated_and_saved(conn):
    client = FakeClient(
        tool_use("update_profile", {"fields": {"remote_pref": "maybe"}}),  # invalid enum: model gets an error
        tool_use("update_profile", {"fields": {"skills": ["python", "sql"], "remote_pref": "remote"}}, id="tu_2"),
        final("Saved.", []))
    run(conn, client)
    first_result = client.calls[1]["messages"][-1]["content"][0]
    assert first_result["is_error"] is True
    assert db.get_profile(conn, SID) == {"skills": ["python", "sql"], "remote_pref": "remote"}
    nxt = FakeClient(final("ok", []))
    run(conn, nxt, "hi again")
    assert '"remote_pref": "remote"' in nxt.calls[0]["system"]


def test_get_job_rejects_unknown_ids(conn):
    seen: set[int] = set()
    out = agent.run_tool(conn, FakeEmbedder(), SID, "get_job", {"id": 424242}, seen)
    assert "error" in out and not seen


def test_runaway_loop_falls_back_to_search(conn):
    client = FakeClient(*[tool_use("search_jobs", {"query": "python"}) for _ in range(agent.MAX_ROUNDS)])
    out = run(conn, client)
    assert out["mode"] == "search_only" and "AgentError" in out["note"] and out["jobs"]


def test_bad_final_json_falls_back_to_search(conn):
    bad = NS(stop_reason="end_turn", content=[NS(type="text", text='{"summary": "x"}')])  # picks missing
    out = run(conn, FakeClient(bad))
    assert out["mode"] == "search_only" and "SchemaError" in out["note"]


def test_search_only_mode_needs_no_client(conn):
    out = run(conn, None, "rust systems berlin")
    assert out["mode"] == "search_only" and "note" not in out
    assert out["jobs"][0]["title"] == "Systems Engineer" and out["jobs"][0]["reason"] is None
