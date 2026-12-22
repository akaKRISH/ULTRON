"""SQLite-backed benchmark store and reproducible CPU/GPU latency benchmark suite."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .lifecycle import configure_cuda_env, evict_ollama_model
from .models import BenchmarkRecord
from .scanner import OLLAMA_DEFAULT_URL

_SCHEMA = """
CREATE TABLE IF NOT EXISTS resource_benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target TEXT NOT NULL,
    backend TEXT NOT NULL,
    ok INTEGER NOT NULL,
    cold_ms REAL,
    warm_ms REAL,
    load_ms REAL,
    tok_per_s REAL,
    vram_mb REAL,
    tool_ok INTEGER,
    error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rb_target ON resource_benchmarks(target, backend, id DESC);

CREATE TABLE IF NOT EXISTS routing_decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_kind TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    profile TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_rd_created ON routing_decisions(id DESC);
"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class BenchmarkStore:
    """Thread-safe persistence for local/cloud benchmarks and routing decisions."""

    def __init__(self, db_path: Path | str) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        if str(db_path) != ":memory:":
            self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def record(self, rec: BenchmarkRecord) -> None:
        ts = rec.created_at or _now_iso()
        with self._lock:
            self._db.execute(
                """
                INSERT INTO resource_benchmarks(
                    target, backend, ok, cold_ms, warm_ms, load_ms, tok_per_s, vram_mb, tool_ok, error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.target,
                    rec.backend,
                    1 if rec.ok else 0,
                    rec.cold_ms,
                    rec.warm_ms,
                    rec.load_ms,
                    rec.tok_per_s,
                    rec.vram_mb,
                    None if rec.tool_ok is None else (1 if rec.tool_ok else 0),
                    rec.error[:300],
                    ts,
                ),
            )

    def latest(self) -> dict[tuple[str, str], BenchmarkRecord]:
        """Most recent benchmark result keyed by (target, backend)."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT b.* FROM resource_benchmarks b
                INNER JOIN (
                    SELECT target, backend, MAX(id) AS max_id
                    FROM resource_benchmarks
                    GROUP BY target, backend
                ) g ON b.id = g.max_id
                """
            ).fetchall()
        out: dict[tuple[str, str], BenchmarkRecord] = {}
        for r in rows:
            out[(r["target"], r["backend"])] = BenchmarkRecord(
                target=r["target"],
                backend=r["backend"],
                ok=bool(r["ok"]),
                cold_ms=r["cold_ms"],
                warm_ms=r["warm_ms"],
                load_ms=r["load_ms"],
                tok_per_s=r["tok_per_s"],
                vram_mb=r["vram_mb"],
                tool_ok=None if r["tool_ok"] is None else bool(r["tool_ok"]),
                error=r["error"],
                created_at=r["created_at"],
            )
        return out

    def history(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM resource_benchmarks ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                **dict(r),
                "ok": bool(r["ok"]),
                "tool_ok": None if r["tool_ok"] is None else bool(r["tool_ok"]),
            }
            for r in rows
        ]

    def best_local_model(self, backend: str = "ollama") -> str | None:
        """Select fastest passing tool-capable local model for `backend`."""
        with self._lock:
            rows = self._db.execute(
                """
                SELECT b.* FROM resource_benchmarks b
                INNER JOIN (
                    SELECT target, backend, MAX(id) AS max_id
                    FROM resource_benchmarks
                    GROUP BY target, backend
                ) g ON b.id = g.max_id
                WHERE b.backend = ? AND b.ok = 1 AND (b.tool_ok IS NULL OR b.tool_ok = 1)
                ORDER BY COALESCE(b.tok_per_s, 0) DESC, COALESCE(b.warm_ms, 999999) ASC
                """,
                (backend,),
            ).fetchall()
        return str(rows[0]["target"]) if rows else None

    def record_decision(self, task_kind: str, provider: str, model: str, profile: str, reason: str) -> None:
        with self._lock:
            self._db.execute(
                """
                INSERT INTO routing_decisions(task_kind, provider, model, profile, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (task_kind, provider, model, profile, reason[:240], _now_iso()),
            )

    def recent_decisions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM routing_decisions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def _post_json(url: str, body: dict[str, Any], timeout_s: float = 120.0) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, round((time.perf_counter() - t0) * 1000.0, 1)


def run_ollama_llm_benchmark(
    model: str = "qwen3.5:4b",
    *,
    num_ctx: int = 4096,
    base_url: str = OLLAMA_DEFAULT_URL,
    unload_after: bool = True,
) -> BenchmarkRecord:
    """Measure cold load, warm decode speed, VRAM footprint, and tool call accuracy."""
    base = base_url.rstrip("/")
    try:
        r1, cold_ms = _post_json(
            f"{base}/api/generate",
            {
                "model": model,
                "prompt": "Reply OK.",
                "stream": False,
                "think": False,
                "keep_alive": "20s",
                "options": {"num_ctx": num_ctx, "temperature": 0.0, "num_predict": 8},
            },
        )
        r2, warm_ms = _post_json(
            f"{base}/api/generate",
            {
                "model": model,
                "prompt": "List three benefits of local embeddings concisely.",
                "stream": False,
                "think": False,
                "keep_alive": "20s",
                "options": {"num_ctx": num_ctx, "temperature": 0.0, "num_predict": 64},
            },
        )
        ps_req = urllib.request.Request(f"{base}/api/ps", method="GET")
        vram_mb: float | None = None
        with urllib.request.urlopen(ps_req, timeout=5.0) as ps_resp:
            for item in json.loads(ps_resp.read()).get("models") or []:
                if item.get("name") == model:
                    vram_mb = round(float(item.get("size_vram", 0)) / (1024**2), 1)
                    break

        tool_resp, _ = _post_json(
            f"{base}/api/chat",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Set volume to 35 percent."}],
                "stream": False,
                "think": False,
                "keep_alive": "20s",
                "options": {"num_ctx": num_ctx, "temperature": 0.0},
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "volume_set",
                            "description": "Set speaker volume.",
                            "parameters": {"type": "object", "properties": {"level": {"type": "integer"}}, "required": ["level"]},
                        },
                    }
                ],
            },
        )
        calls = (tool_resp.get("message") or {}).get("tool_calls") or []
        tool_ok = bool(calls and (calls[0].get("function") or {}).get("name") == "volume_set")
        eval_cnt = int(r2.get("eval_count") or 0)
        eval_ns = int(r2.get("eval_duration") or 0)
        tps = round(eval_cnt / (eval_ns / 1e9), 1) if eval_cnt and eval_ns else None
        load_ms = round(float(r1.get("load_duration") or 0) / 1e6, 1)
        return BenchmarkRecord(
            target=model,
            backend="ollama",
            ok=True,
            cold_ms=cold_ms,
            warm_ms=warm_ms,
            load_ms=load_ms,
            tok_per_s=tps,
            vram_mb=vram_mb,
            tool_ok=tool_ok,
        )
    except Exception as exc:  # noqa: BLE001
        return BenchmarkRecord(target=model, backend="ollama", ok=False, error=str(exc), tool_ok=False)
    finally:
        if unload_after:
            evict_ollama_model(model, base)


def run_ollama_embed_benchmark(
    model: str = "bge-m3:latest",
    *,
    base_url: str = OLLAMA_DEFAULT_URL,
    unload_after: bool = True,
) -> BenchmarkRecord:
    base = base_url.rstrip("/")
    try:
        r1, cold_ms = _post_json(
            f"{base}/api/embed",
            {"model": model, "input": ["JARVIS local semantic index test."], "keep_alive": "20s"},
        )
        _, warm_ms = _post_json(
            f"{base}/api/embed",
            {"model": model, "input": ["First query string.", "Second query string."], "keep_alive": "20s"},
        )
        load_ms = round(float(r1.get("load_duration") or 0) / 1e6, 1)
        return BenchmarkRecord(
            target=model,
            backend="ollama_embed",
            ok=bool(r1.get("embeddings")),
            cold_ms=cold_ms,
            warm_ms=warm_ms,
            load_ms=load_ms,
        )
    except Exception as exc:  # noqa: BLE001
        return BenchmarkRecord(target=model, backend="ollama_embed", ok=False, error=str(exc))
    finally:
        if unload_after:
            evict_ollama_model(model, base)


def run_whisper_benchmark(model_name: str = "small.en", device: str = "cuda") -> BenchmarkRecord:
    """Compare CPU int8 vs CUDA int8_float16 faster-whisper latency on synthetic 2s audio."""
    try:
        import numpy as np
        from faster_whisper import WhisperModel

        if device == "cuda":
            configure_cuda_env()
        compute_type = "int8_float16" if device == "cuda" else "int8"
        pcm = (np.random.randn(32000) * 0.01).astype("float32")
        t0 = time.perf_counter()
        model = WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=True)
        load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        t1 = time.perf_counter()
        list(model.transcribe(pcm, language="en", beam_size=1)[0])
        cold_ms = round((time.perf_counter() - t1) * 1000.0, 1)
        t2 = time.perf_counter()
        list(model.transcribe(pcm, language="en", beam_size=1)[0])
        warm_ms = round((time.perf_counter() - t2) * 1000.0, 1)
        del model
        return BenchmarkRecord(
            target=f"whisper:{model_name}",
            backend=device,
            ok=True,
            cold_ms=cold_ms,
            warm_ms=warm_ms,
            load_ms=load_ms,
        )
    except Exception as exc:  # noqa: BLE001
        return BenchmarkRecord(target=f"whisper:{model_name}", backend=device, ok=False, error=str(exc))
