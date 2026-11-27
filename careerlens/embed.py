"""Embeddings behind a tiny interface: swap providers by writing another class with .name and .embed()."""
import numpy as np


class FastEmbedEmbedder:
    """all-MiniLM-L6-v2 via ONNX (fastembed): same model as sentence-transformers, without PyTorch (small enough for a free host)."""

    name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        from fastembed import TextEmbedding  # lazy: tests and search-only mode never load the model
        self._model = TextEmbedding(self.name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Returns float32 array (n, 384), each row L2-normalized."""
        # batch_size 8: same speed as fastembed's default 256, but peak RAM ~390 MB instead of ~1.7 GB (measured, 128 jobs)
        v = np.array(list(self._model.embed(texts, batch_size=8)), dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def job_text(row) -> str:
    # The header ("Company | Role | Location") comes first, so it survives the model's 256-token cut-off.
    return f"{row['title']}. {row['company']}. {row['location'] or ''}. {row['description']}"


def index_embeddings(conn, embedder) -> int:
    """Embed active jobs that have no vector yet, or whose text/model changed. Returns how many."""
    rows = conn.execute(
        """SELECT j.id, j.title, j.location, j.description, j.content_hash, c.name AS company
           FROM jobs j JOIN companies c ON c.id = j.company_id
           LEFT JOIN job_embeddings e ON e.job_id = j.id
           WHERE j.is_active = 1
             AND (e.job_id IS NULL OR e.content_hash != j.content_hash OR e.model != ?)""",
        (embedder.name,),
    ).fetchall()
    for i in range(0, len(rows), 64):  # batches keep memory flat
        batch = rows[i:i + 64]
        vecs = embedder.embed([job_text(r) for r in batch])
        conn.executemany(
            "INSERT OR REPLACE INTO job_embeddings(job_id, model, content_hash, vector) VALUES (?,?,?,?)",
            [(r["id"], embedder.name, r["content_hash"], v.tobytes()) for r, v in zip(batch, vecs)],
        )
    conn.commit()
    return len(rows)
