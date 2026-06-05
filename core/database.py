import pickle
from pathlib import Path

import numpy as np

# Module-level cache so .pkl files are read once per process lifetime
_cache: dict = {}


def load_database(pkl_path: str) -> dict:
    if pkl_path not in _cache:
        with open(pkl_path, "rb") as f:
            _cache[pkl_path] = pickle.load(f)
    return _cache[pkl_path]


def save_database(database: dict, pkl_path: str):
    Path(pkl_path).parent.mkdir(parents=True, exist_ok=True)
    with open(pkl_path, "wb") as f:
        pickle.dump(database, f)
    # Invalidate cache entry if present
    _cache.pop(pkl_path, None)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-10)
    b = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a, b))


def query_database(
    embedding: np.ndarray,
    database: dict,
    threshold: float = 0.4,
) -> tuple[str, float]:
    """
    Nearest-neighbour search by cosine similarity.
    database format: {name: [embedding_vectors]}
    Returns (name, confidence) or ("Unknown", 0.0) when below threshold.
    """
    best_name = "Unknown"
    best_score = -1.0

    for name, embeddings in database.items():
        for db_emb in embeddings:
            score = cosine_similarity(embedding, np.array(db_emb))
            if score > best_score:
                best_score = score
                best_name = name

    if best_score < threshold:
        return "Unknown", 0.0

    return best_name, best_score
