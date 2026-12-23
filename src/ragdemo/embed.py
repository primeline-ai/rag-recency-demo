"""Cached, L2-normalised embeddings from local Ollama."""
import json
from pathlib import Path

import numpy as np
import requests

MODEL = "bge-m3"
DIMENSIONS = 1024
BATCH_SIZE = 32
URL = "http://localhost:11434/api/embed"


def embed_texts(
    texts: dict[str, str],
    *,
    model: str = MODEL,
    queries: bool = False,
    cache_dir: Path = Path("cache"),
) -> np.ndarray:
    ids = list(texts)
    prefix = "query-embeddings" if queries else "embeddings"
    stem = f"{prefix}-{model}"
    vector_file = cache_dir / f"{stem}.npy"
    id_file = cache_dir / f"{stem}-ids.json"
    if vector_file.exists() and id_file.exists():
        if json.loads(id_file.read_text(encoding="utf-8")) == ids:
            vectors = np.load(vector_file, allow_pickle=False)
            if vectors.shape == (len(ids), DIMENSIONS):
                return vectors

    batches = []
    with requests.Session() as session:
        for start in range(0, len(ids), BATCH_SIZE):
            batch_ids = ids[start:start + BATCH_SIZE]
            response = session.post(
                URL,
                json={"model": model, "input": [texts[doc_id] for doc_id in batch_ids]},
                timeout=600,
            )
            response.raise_for_status()
            vectors = np.asarray(response.json()["embeddings"], dtype=np.float32)
            if vectors.shape != (len(batch_ids), DIMENSIONS):
                raise ValueError(f"Unexpected embedding shape: {vectors.shape}")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("Ollama returned a non-finite or zero embedding")
            batches.append(vectors / norms)
    result = np.concatenate(batches) if batches else np.empty((0, DIMENSIONS), dtype=np.float32)

    cache_dir.mkdir(parents=True, exist_ok=True)
    partial_vectors = vector_file.with_suffix(".tmp.npy")
    partial_ids = id_file.with_suffix(".tmp.json")
    np.save(partial_vectors, result, allow_pickle=False)
    partial_ids.write_text(json.dumps(ids), encoding="utf-8")
    # Publish IDs last, so an interrupted refresh cannot validate stale IDs.
    id_file.unlink(missing_ok=True)
    partial_vectors.replace(vector_file)
    partial_ids.replace(id_file)
    return result
