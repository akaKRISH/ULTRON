"""Resource-aware workload concurrency gating prioritizing voice and foreground OS work."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Literal

from .models import HardwareSnapshot, ProfileBudget
from .profiles import ProfileEngine

WorkloadKind = Literal["agent", "bg_task", "embed", "omnivoice"]


class WorkloadScheduler:
    """Gates background agents, indexing, and optional heavy TTS using live ResourceProfile budgets."""

    def __init__(self, profile_engine: ProfileEngine) -> None:
        self._engine = profile_engine
        self._budget: ProfileBudget | None = None
        self._active: dict[WorkloadKind, int] = {"agent": 0, "bg_task": 0, "embed": 0, "omnivoice": 0}
        self._lock = asyncio.Lock()

    @property
    def budget(self) -> ProfileBudget | None:
        return self._budget

    def active_counts(self) -> dict[str, int]:
        return dict(self._active)

    def update(
        self,
        snap: HardwareSnapshot,
        *,
        voice_active: bool = False,
        intensive_requested: bool = False,
    ) -> ProfileBudget:
        self._budget = self._engine.evaluate(
            snap,
            voice_active=voice_active,
            intensive_requested=intensive_requested,
        )
        return self._budget

    def max_concurrency(self, kind: WorkloadKind) -> int:
        if self._budget is None:
            return 1
        if kind == "agent":
            return self._budget.max_agents
        if kind == "bg_task":
            return self._budget.max_bg_tasks
        if kind == "embed":
            return 1 if self._budget.allow_embeddings else 0
        if kind == "omnivoice":
            return 1 if self._budget.allow_omnivoice else 0
        return 0

    def can_run_background(self, kind: WorkloadKind) -> bool:
        limit = self.max_concurrency(kind)
        if limit <= 0:
            return False
        if self._budget and self._budget.profile == "interactive" and kind in ("agent", "bg_task", "embed"):
            return False
        return self._active.get(kind, 0) < limit

    @contextlib.asynccontextmanager
    async def slot(self, kind: WorkloadKind) -> AsyncIterator[bool]:
        """Try to claim a concurrency slot immediately without blocking voice or event loop."""
        async with self._lock:
            if not self.can_run_background(kind):
                yield False
                return
            self._active[kind] = self._active.get(kind, 0) + 1
        try:
            yield True
        finally:
            async with self._lock:
                self._active[kind] = max(0, self._active.get(kind, 0) - 1)
