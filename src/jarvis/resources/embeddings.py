"""Local semantic embedding client via Ollama bge-m3 with ResourceManager gating and hybrid RRF."""

from __future__ import annotations

import json
import math
import struct
import urllib.request
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from .scanner import OLLAMA_DEFAULT_URL

if TYPE_CHECKING:
    from .manager import ResourceManager

EMBED_MODEL = "bge-m3:latest"


def pack_vector(vec: Sequence[float]) -> bytes:
    """Pack float32 vector compactly into SQLite BLOB bytes."""
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def unpack_vector(blob: bytes) -> list[float]:
    """Unpack compact float32 BLOB bytes."""
    if not blob or len(blob) % 4 != 0:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Normalized cosine similarity in [-1.0, 1.0]; 0.0 for empty/mismatched vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def rrf_fuse(
    lexical_ids: Sequence[str],
    semantic_ids: Sequence[str],
    *,
    k: int = 60,
    limit: int = 10,
) -> list[str]:
    """Merge keyword FTS5 and semantic vector rankings with Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for rank, item_id in enumerate(lexical_ids, start=1):
        scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    for rank, item_id in enumerate(semantic_ids, start=1):
        scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [item_id for item_id, _ in ranked[:limit]]


def ollama_embed(
    texts: Sequence[str],
    *,
    model: str = EMBED_MODEL,
    base_url: str = OLLAMA_DEFAULT_URL,
    keep_alive: str | int = "60s",
    timeout_s: float = 15.0,
) -> list[list[float]]:
    """Compute embeddings via local Ollama /api/embed without loading unnecessary LLMs."""
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return []
    url = f"{base_url.rstrip('/')}/api/embed"
    payload = json.dumps({"model": model, "input": cleaned, "keep_alive": keep_alive}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    vectors = data.get("embeddings") or []
    return [[float(v) for v in vec] for vec in vectors]


def embed_one_gated(
    text: str,
    *,
    resource_manager: ResourceManager | None = None,
    allow_during_interactive: bool = False,
    model: str = EMBED_MODEL,
    base_url: str = OLLAMA_DEFAULT_URL,
) -> list[float] | None:
    """Embed a single text using bge-m3 only when resource headroom and profile permit."""
    if not text.strip():
        return None
    if resource_manager is not None:
        budget = resource_manager.refresh_profile()
        if budget.profile == "low_resource" or budget.profile == "battery":
            return None
        if budget.profile == "interactive" and not allow_during_interactive:
            return None
    try:
        vecs = ollama_embed([text[:4000]], model=model, base_url=base_url, timeout_s=12.0)
        return vecs[0] if vecs else None
    except Exception:  # noqa: BLE001
        return None
