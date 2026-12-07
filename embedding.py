"""Builds and searches the small per-challenge FAISS index of patent embeddings.

Extracted from the health pipeline's step1_rebuild_faiss.py (index build) and
step3_hybrid.py (search). The model, normalisation and IndexFlatIP construction
are unchanged, including the macOS torch/OpenMP guards, which took real
debugging to land and are easy to lose in a port.

Two deliberate differences from the health pipeline:

1. Indices are per-challenge and small (hundreds of patents, not 22k), so they
   are built on demand rather than rebuilt as a global artifact.

2. No min-max score normalisation. The health pipeline normalised across a
   fixed 22k corpus, where the spread is meaningful. Here the corpus arrives
   already relevance-filtered by retrieval, so min-max would stretch trivial
   differences across the full 0-1 range and make ranking noise-dominated.
   Raw cosine similarity is used instead and stays comparable across challenges.

Heavy imports are deferred so the pipeline logic is unit-testable without
faiss / torch / sentence-transformers installed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import config

_model = None


def _setup_env() -> None:
    """Must run before torch or faiss import. Carried over verbatim."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def get_model():
    """Load (once) the sentence-transformer used by the health pipeline."""
    global _model
    if _model is not None:
        return _model

    _setup_env()
    import faiss  # noqa: F401  # import before torch (AVX2/OpenMP segfault on macOS x86_64)
    import torch

    torch.backends.mps.is_available = lambda: False
    torch.backends.mps.is_built = lambda: False
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from sentence_transformers import SentenceTransformer

    _model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    return _model


def embed_texts(texts: list[str]):
    """Return L2-normalised embeddings (cosine similarity via inner product)."""
    model = get_model()
    return model.encode(
        texts,
        normalize_embeddings=True,
        device="cpu",
        batch_size=config.EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
    )


def corpus_text(patent: dict) -> str:
    """Same title + abstract concatenation the health pipeline embedded."""
    return f"{patent.get('title') or ''}. {patent.get('abstract') or ''}".strip()


def build_index(patents: list[dict], out_dir: Path) -> dict:
    """
    Build a per-challenge FAISS index over `patents`.

    Writes corpus.faiss + corpus_ids.json into out_dir. Returns a summary dict.
    """
    _setup_env()
    import faiss
    import numpy as np

    if not patents:
        return {"vectors": 0, "index_path": None, "ids_path": None}

    ids = [p["patent_id"] for p in patents]
    vecs = embed_texts([corpus_text(p) for p in patents])
    vecs = np.asarray(vecs, dtype="float32")

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "corpus.faiss"
    ids_path = out_dir / "corpus_ids.json"
    faiss.write_index(index, str(index_path))
    ids_path.write_text(json.dumps(ids, indent=2))

    return {
        "vectors": int(index.ntotal),
        "dim": int(vecs.shape[1]),
        "index_path": str(index_path),
        "ids_path": str(ids_path),
    }


def search(query: str, out_dir: Path, top_k: int | None = None) -> list[dict]:
    """
    Search a previously built per-challenge index.

    Returns [{patent_id, score, rank}] by raw cosine similarity, descending.
    """
    _setup_env()
    import faiss
    import numpy as np

    index_path = out_dir / "corpus.faiss"
    ids_path = out_dir / "corpus_ids.json"
    if not index_path.exists():
        raise FileNotFoundError(f"No index at {index_path}. Run Stage 4 first.")

    index = faiss.read_index(str(index_path))
    ids = json.loads(ids_path.read_text())

    emb = np.asarray(embed_texts([query]), dtype="float32")
    k = min(top_k or index.ntotal, index.ntotal)
    scores, indices = index.search(emb, k)

    out = []
    for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
        if idx == -1:
            continue
        out.append({"patent_id": ids[idx], "score": float(score), "rank": rank})
    return out
