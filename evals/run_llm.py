"""LLM-output eval: python -m evals.run_llm   (needs ANTHROPIC_API_KEY; spends real tokens: ~34 agent runs)

Runs the real agent on every query in queries.txt against the frozen corpus and measures two things:
  schema-valid %  = runs whose final answer parsed as RankedAnswer / runs that reached a final answer
  grounded %      = picks that survive `agent.ground` (id came from a tool result this turn, no unsupported
                    salary figure) / all picks the model made
"Grounded" is a mechanical check. It does NOT judge whether a reason is a faithful summary of the post.
Without a key nothing is run and results_llm.md says NOT MEASURED.
"""
import os
import uuid
from pathlib import Path

import anthropic

from careerlens import agent, db
from careerlens.embed import FastEmbedEmbedder

HERE = Path(__file__).parent


def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        text = "LLM-output eval: **NOT MEASURED** (no ANTHROPIC_API_KEY was set when this was run).\n"
        (HERE / "results_llm.md").write_text(text)
        print(text)
        return
    conn = db.connect(os.environ.get("EVAL_DB", "data/eval.db"))
    client, emb = anthropic.Anthropic(), FastEmbedEmbedder()
    queries = (HERE / "queries.txt").read_text().splitlines()
    ok = bad_schema = other_err = kept = dropped = 0
    dropped_why: dict[str, int] = {}
    for q in queries:
        sid = str(uuid.uuid4())
        db.ensure_session(conn, sid)
        try:
            res = agent.run_agent(conn, client, emb, sid, q)
        except agent.SchemaError:
            bad_schema += 1
            continue
        except (agent.AgentError, anthropic.APIError):
            other_err += 1
            continue
        ok += 1
        kept += len(res["jobs"])
        for d in res["dropped"]:
            dropped += 1
            dropped_why[d["why"]] = dropped_why.get(d["why"], 0) + 1
    reached = ok + bad_schema
    lines = [f"Model: `{agent.MODEL}` | queries: {len(queries)} | corpus: frozen eval snapshot\n",
             "| Metric | Value |", "|---|---|",
             f"| Runs reaching a final answer | {reached}/{len(queries)} (other failures: {other_err}) |",
             f"| Schema-valid final answers | {ok}/{reached} |",
             f"| Grounded picks | {kept}/{kept + dropped} |", ""]
    lines += [f"- dropped: {why} x{n}" for why, n in dropped_why.items()]
    text = "\n".join(lines) + "\n"
    (HERE / "results_llm.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
