from functools import lru_cache
import hashlib
import os
import threading
from typing import Optional

import numpy as np
import torch

_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_EMBED_DIM = 384
_model_lock = threading.Lock()
_model_instance = None
_model_load_failed = False

def _deterministic_hash_embedding(text: str, dim: int = _EMBED_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = (text or "").lower().split()
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec

def get_embedding_model(device: Optional[str] = None):
    global _model_instance, _model_load_failed
    if _model_instance is not None or _model_load_failed:
        return _model_instance

    with _model_lock:
        if _model_instance is not None or _model_load_failed:
            return _model_instance
        try:
            from sentence_transformers import SentenceTransformer

            target_device = device
            if target_device is None:
                target_device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                _model_instance = SentenceTransformer(_MODEL_NAME, device=target_device, local_files_only=True)
            except Exception:
                _model_instance = SentenceTransformer(_MODEL_NAME, device=target_device)
        except Exception:
            _model_load_failed = True
            _model_instance = None
    return _model_instance

@lru_cache(maxsize=65536)
def _encode_cached(sentence: str) -> tuple:
    model = get_embedding_model()
    if model is None:
        emb = _deterministic_hash_embedding(sentence, _EMBED_DIM)
    else:
        with _model_lock:
            emb = model.encode(sentence, convert_to_numpy=True, show_progress_bar=False)
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
    return tuple(emb.tolist())

def get_sentence_embedding(sentence: str) -> np.ndarray:
    return np.asarray(_encode_cached(str(sentence or "")), dtype=np.float32)

def clear_embedding_cache() -> None:
    _encode_cached.cache_clear()
