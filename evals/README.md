# Retrieval evals

**Corpus.** A frozen snapshot of the index (`data/eval.db`, made with `VACUUM INTO` from the live DB; HN threads
`50338728`, `49922569`, `49522897`). The snapshot is not committed (it holds third-party HN text). The live index
changes daily, so evals never run against it. Labels refer to HN comment ids, which are stable.

**Queries.** `queries.txt`, 34 realistic searches written *before* looking at what the search returns.

**Labels.** `labels.json`. For each query, the top 8 of BM25, embeddings and hybrid were pooled (`candidates.py`),
the method that found each job was hidden, and each pooled post was judged. Jobs no method surfaced were never judged,
which slightly favours these three methods (standard pooling bias).

Rubric. A post is relevant if a job-seeker typing this query would want to see it:
1. It advertises an opening matching the query's role / skill / domain / location.
2. It does not break an explicit constraint in the query (remote, location, junior/intern level, visa).
3. Skill-only queries ("Rust systems programming") do not restrict seniority.
4. A tool that is only one item in a long stack list, or a company that merely uses it, does not count.
5. Posts by job *seekers* (the thread also contains some) are never relevant.

Known label noise: some posts are multi-role lists, so "does this post contain a matching role" is a judgment call.
Those cases are in the `borderline` field of `labels.json`.

**Who labelled.** The first draft was proposed by Claude from reading each post. It only counts as the final
ground truth once Shubham has reviewed it (`status` in `labels.json`). The README table must say which it was.

**Metrics** (`run_retrieval.py`, binary relevance, cut-off 10): hit@5, MRR@10, nDCG@10, averaged over queries.
34 queries is a small sample; differences of a few points between methods are within noise.

Run: `python -m evals.candidates` (review sheet), `python -m evals.run_retrieval` (metrics).
