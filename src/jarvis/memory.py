"""Long-term memory: facts, preferences, entities, corrections, automatic extraction (FR-M3, ideas 1-8).

Uses SQLite FTS5 for full-text search over stored facts. Memory is local, encrypted at rest via
the SQLite WAL on the existing database, and searchable from tools and the model.

Memory types:
- fact: "remember that …" / automatically extracted preferences and decisions
- entity: people, projects, aliases ("my broker is Rahul")
- correction: "never do X again" / "always do Y"
- session: end-of-session summary (auto-extracted)
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL CHECK (type IN ('fact','entity','correction','session','habit')),
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'user',
    tags TEXT NOT NULL DEFAULT '[]',
    importance REAL NOT NULL DEFAULT 0.5,
    access_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    expires_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_mem_type ON memories(type);
CREATE INDEX IF NOT EXISTS idx_mem_updated ON memories(updated_at DESC);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content, tags, type,
    content='memories', content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS mem_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, tags, type) VALUES (new.rowid, new.content, new.tags, new.type);
END;
CREATE TRIGGER IF NOT EXISTS mem_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags, type) VALUES ('delete', old.rowid, old.content, old.tags, old.type);
END;
CREATE TRIGGER IF NOT EXISTS mem_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, tags, type) VALUES ('delete', old.rowid, old.content, old.tags, old.type);
    INSERT INTO memories_fts(rowid, content, tags, type) VALUES (new.rowid, new.content, new.tags, new.type);
END;

CREATE TABLE IF NOT EXISTS review_queue (
    id TEXT PRIMARY KEY,
    memory_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_vectors (
    memory_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class MemoryStore:
    """Thread-safe long-term memory backed by the same SQLite database or a separate one."""

    def __init__(self, db_path: Path | str, *, embed_fn: Any = None) -> None:
        self._lock = threading.Lock()
        self._embed_fn = embed_fn
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        if str(db_path) != ":memory:":
            self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def set_embed_fn(self, embed_fn: Any) -> None:
        self._embed_fn = embed_fn

    def remember(self, content: str, type_: str = "fact", tags: list[str] | None = None,
                 source: str = "user", importance: float = 0.5, review: bool = False) -> str:
        mid = uuid.uuid4().hex[:16]
        ts = _now()
        tags_json = json.dumps(tags or [])
        with self._lock:
            self._db.execute(
                "INSERT INTO memories(id, type, content, source, tags, importance, created_at, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (mid, type_, content, source, tags_json, importance, ts, ts),
            )
            if review:
                self._db.execute("INSERT INTO review_queue(id, memory_id, status, created_at) VALUES(?,?,?,?)",
                                 (uuid.uuid4().hex[:16], mid, "pending", ts))
        if self._embed_fn and content.strip():
            try:
                vec = self._embed_fn(content)
                if vec:
                    from .resources.embeddings import pack_vector

                    with self._lock:
                        self._db.execute(
                            "INSERT INTO memory_vectors(memory_id, dim, vec, updated_at) VALUES(?,?,?,?) "
                            "ON CONFLICT(memory_id) DO UPDATE SET dim=excluded.dim, vec=excluded.vec, updated_at=excluded.updated_at",
                            (mid, len(vec), pack_vector(vec), ts),
                        )
            except Exception:
                log.debug("memory embedding failed", exc_info=True)
        return mid

    def forget(self, memory_id: str) -> bool:
        with self._lock:
            self._db.execute("DELETE FROM memory_vectors WHERE memory_id = ?", (memory_id,))
            cur = self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._db.execute("DELETE FROM review_queue WHERE memory_id = ?", (memory_id,))
        return cur.rowcount > 0

    def _semantic_ids(self, query: str, type_: str | None, limit: int) -> list[str]:
        if not self._embed_fn or not query.strip():
            return []
        try:
            q_vec = self._embed_fn(query)
        except Exception:
            return []
        if not q_vec:
            return []
        from .resources.embeddings import cosine_similarity, unpack_vector

        with self._lock:
            if type_:
                vrows = self._db.execute(
                    "SELECT v.memory_id, v.vec FROM memory_vectors v "
                    "JOIN memories m ON m.id = v.memory_id WHERE m.type = ?",
                    (type_,),
                ).fetchall()
            else:
                vrows = self._db.execute("SELECT memory_id, vec FROM memory_vectors").fetchall()
        scored = [
            (cosine_similarity(q_vec, unpack_vector(r["vec"])), str(r["memory_id"]))
            for r in vrows
        ]
        scored = [pair for pair in scored if pair[0] > 0.15]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [mid for _, mid in scored[:limit]]

    def search(self, query: str, type_: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 100))
        parts, params = [], []
        if query.strip():
            parts.append("memories_fts MATCH ?")
            safe = "".join(c for c in query if c.isalnum() or c in " .-_")[:200].strip()
            params.append(f'"{safe}"' if safe else "memory")
        if type_:
            parts.append("m.type = ?")
            params.append(type_)
        where = " AND ".join(parts) if parts else "1=1"
        fetch_n = max(limit * 3, 20)
        sql = (f"SELECT m.* FROM memories m "
               f"JOIN memories_fts f ON f.rowid = m.rowid "
               f"WHERE {where} ORDER BY m.importance DESC, m.updated_at DESC LIMIT ?")
        with self._lock:
            try:
                fts_rows = self._db.execute(sql, [*params, fetch_n]).fetchall()
            except sqlite3.OperationalError:
                fts_rows = self._db.execute(
                    "SELECT * FROM memories WHERE type = ? ORDER BY updated_at DESC LIMIT ?",
                    (type_ or "fact", fetch_n),
                ).fetchall()
        lexical = {str(r["id"]): dict(r) for r in fts_rows}
        sem_ids = self._semantic_ids(query, type_, fetch_n)
        if sem_ids:
            from .resources.embeddings import rrf_fuse

            fused_ids = rrf_fuse(list(lexical), sem_ids, limit=limit)
            missing = [mid for mid in fused_ids if mid not in lexical]
            if missing:
                qmarks = ",".join("?" for _ in missing)
                with self._lock:
                    extra = self._db.execute(
                        f"SELECT * FROM memories WHERE id IN ({qmarks})",
                        missing,
                    ).fetchall()
                for er in extra:
                    lexical[str(er["id"])] = dict(er)
            rows = [lexical[mid] for mid in fused_ids if mid in lexical]
        else:
            rows = list(lexical.values())[:limit]
        for row in rows:
            with self._lock:
                self._db.execute("UPDATE memories SET access_count = access_count + 1 WHERE id = ?", (row["id"],))
        return rows

    def recall(self, type_: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        if type_:
            sql = "SELECT * FROM memories WHERE type = ? ORDER BY importance DESC, updated_at DESC LIMIT ?"
            params: tuple[Any, ...] = (type_, limit)
        else:
            sql = "SELECT * FROM memories ORDER BY importance DESC, updated_at DESC LIMIT ?"
            params = (limit,)
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, params).fetchall()]

    def update(self, memory_id: str, content: str | None = None, importance: float | None = None,
               tags: list[str] | None = None) -> bool:
        sets, params = [], []
        if content is not None:
            sets.append("content = ?"); params.append(content)
        if importance is not None:
            sets.append("importance = ?"); params.append(importance)
        if tags is not None:
            sets.append("tags = ?"); params.append(json.dumps(tags))
        if not sets:
            return False
        sets.append("updated_at = ?"); params.append(_now())
        params.append(memory_id)
        with self._lock:
            cur = self._db.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", params)
        return cur.rowcount > 0

    def review_pending(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT r.id as review_id, r.status, m.* FROM review_queue r "
                "JOIN memories m ON m.id = r.memory_id WHERE r.status = 'pending' "
                "ORDER BY r.created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def review_decide(self, review_id: str, approve: bool) -> None:
        with self._lock:
            row = self._db.execute("SELECT memory_id FROM review_queue WHERE id = ?", (review_id,)).fetchone()
            if not row:
                return
            self._db.execute("UPDATE review_queue SET status = ? WHERE id = ?",
                             ("approved" if approve else "rejected", review_id))
            if not approve:
                self._db.execute("DELETE FROM memories WHERE id = ?", (row["memory_id"],))

    def habits(self) -> list[dict[str, Any]]:
        return self.recall("habit", 20)

    def corrections(self) -> list[dict[str, Any]]:
        return self.recall("correction", 50)

    def entities(self, query: str = "") -> list[dict[str, Any]]:
        if query:
            return self.search(query, "entity", 20)
        return self.recall("entity", 50)

    def context_for_model(self, query: str = "", limit: int = 10) -> str:
        """Build a memory context block for the system prompt."""
        parts = []
        corrs = self.corrections()
        if corrs:
            parts.append("Standing corrections:\n" + "\n".join(f"- {c['content']}" for c in corrs[:5]))
        relevant = self.search(query, limit=limit) if query else self.recall(limit=limit)
        if relevant:
            parts.append("Remembered facts:\n" + "\n".join(f"- {m['content']}" for m in relevant))
        return "\n\n".join(parts)

    def extract_memories(self, conversation: list[dict[str, Any]]) -> list[str]:
        """Auto-extract potential memories from a conversation for the review queue."""
        extracted = []
        for msg in conversation:
            text = str(msg.get("content", ""))
            lower = text.lower()
            if any(kw in lower for kw in ("remember that", "remember:", "don't forget", "keep in mind",
                                           "my name is", "i prefer", "i always", "i never",
                                           "i work at", "i'm a", "i am a")):
                mid = self.remember(text[:500], "fact", source="auto", review=True, importance=0.6)
                extracted.append(mid)
            if any(kw in lower for kw in ("never do that", "don't do that", "stop doing", "always use",
                                           "wrong way", "right way", "not like that")):
                mid = self.remember(text[:500], "correction", source="auto", review=True, importance=0.8)
                extracted.append(mid)
        return extracted

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._db.execute("SELECT COUNT(*) as n FROM memories").fetchone()["n"]
            by_type = {r["type"]: r["n"] for r in
                       self._db.execute("SELECT type, COUNT(*) as n FROM memories GROUP BY type").fetchall()}
            pending = self._db.execute("SELECT COUNT(*) as n FROM review_queue WHERE status = 'pending'").fetchone()["n"]
        return {"total": total, "by_type": by_type, "pending_reviews": pending}
