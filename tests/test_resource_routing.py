"""Tests for local-first fast routing, ModelLadder wiring, bge-m3 hybrid search, and workload gating."""

from __future__ import annotations

import asyncio

import pytest

from jarvis.config import PROVIDER_BY_ID
from jarvis.providers import Completion, Router, selector
from jarvis.store import Store


class _StubProvider:
    def __init__(self, spec, models):
        self.spec = spec
        self.models = models
        self.calls: list[dict] = []

    async def list_models(self):
        return self.models

    async def stream(self, model, system, messages, tools_):
        self.calls.append({"model": model, "tools": len(tools_)})
        yield Completion(f"ok from {self.spec.id}/{model}")

    async def aclose(self):
        pass


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def test_bge_m3_excluded_from_chat_candidates() -> None:
    assert selector.is_chat_candidate("bge-m3:latest") is False
    assert selector.is_chat_candidate("nomic-embed-text:latest") is False
    assert selector.is_chat_candidate("qwen3.5:4b") is True


async def test_router_prefers_local_for_fast_role_and_cloud_for_smart_role(store: Store) -> None:
    from jarvis.resources import ResourceManager
    from jarvis.resources.models import LocalModelInfo, SoftwareInventory

    mgr = ResourceManager(":memory:")
    fake_inv = SoftwareInventory(
        scanned_at="2026-11-29T01:00:00Z",
        ollama_running=True,
        local_models=(
            LocalModelInfo("qwen3.5:4b", "ollama", 3.32, "4.2B", "Q4_K_M", 262144, ("completion", "vision", "tools"), 3050.0, 0.0, True),
            LocalModelInfo("qwen3.5:9b", "ollama", 6.55, "9.0B", "Q4_K_M", 262144, ("completion", "vision", "tools"), 6700.0, 1200.0, False),
        ),
    )
    mgr.scan_software = lambda force=False, max_age_s=30.0: fake_inv  # type: ignore[method-assign]

    anth = _StubProvider(PROVIDER_BY_ID["anthropic"], ["claude-sonnet-5-5"])
    oll = _StubProvider(PROVIDER_BY_ID["ollama"], ["qwen3.5:4b", "qwen3.5:9b", "bge-m3:latest"])

    router = Router(
        store.get_settings,
        factory=lambda spec, key: anth if spec.id == "anthropic" else oll,
        key_lookup=lambda pid: "k" if pid == "anthropic" else None,
        resource_manager=mgr,
    )
    store.update_settings({"models": {"anthropic": "claude-sonnet-5-5", "ollama": "qwen3.5:4b"}})
    await router.probe()

    fast_routes = router.candidates("fast")
    smart_routes = router.candidates("smart")
    assert fast_routes[0].provider == "ollama"
    assert fast_routes[0].model == "qwen3.5:4b"
    assert smart_routes[0].provider == "anthropic"

    # Attempting to pin oversized 9b model gets blocked by ResourceManager admission when resource_manager attached
    assert mgr.admit_local_model("qwen3.5:9b").allowed is False
    mgr.close()


def test_memory_and_file_index_support_semantic_rrf_and_fts_fallback() -> None:
    from jarvis.file_index import FileIndex
    from jarvis.memory import MemoryStore

    # Deterministic mock embedder mapping meanings even with zero keyword overlap!
    def fake_embed(text: str) -> list[float]:
        low = text.lower()
        if any(w in low for w in ("cuda", "gpu", "graphics", "vram")):
            return [1.0, 0.0, 0.0]
        if any(w in low for w in ("audio", "microphone", "whisper")):
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    mem = MemoryStore(":memory:", embed_fn=fake_embed)
    m_gpu = mem.remember("RTX 3050 delivers 6144 MiB VRAM for local CUDA acceleration.", type_="fact")
    mem.remember("Headphones use Realtek WASAPI output.", type_="fact")
    hits = mem.search("graphics card memory", limit=5)
    assert hits and hits[0]["id"] == m_gpu
    mem.close()

    # Fallback works without embedder (FTS5 keyword search)
    mem2 = MemoryStore(":memory:", embed_fn=None)
    mem2.remember("Python 3.12 virtual environment runs pytest cleanly.", type_="fact")
    assert len(mem2.search("pytest", limit=5)) == 1
    mem2.close()

    fi = FileIndex(":memory:", embed_fn=fake_embed)
    fi._db.execute(
        "INSERT INTO indexed_files(path, name, ext, size, hash, content, indexed_at) VALUES(?,?,?,?,?,?,?)",
        ("notes/gpu.md", "gpu.md", ".md", 60, "h1", "NVIDIA Ampere compute unit runs faster-whisper", "2026-11-29T00:00:00Z"),
    )
    fi.index_embedding("notes/gpu.md", "NVIDIA Ampere compute unit runs faster-whisper graphics VRAM")
    fhits = fi.search("cuda vram", limit=5)
    assert fhits and fhits[0]["path"] == "notes/gpu.md"
    fi.close()


@pytest.mark.asyncio
async def test_background_runner_defers_when_scheduler_blocks_during_voice(store: Store) -> None:
    from jarvis.background_tasks import BackgroundTaskEngine, TaskRunner
    from jarvis.resources.profiles import ProfileEngine
    from jarvis.resources.scheduler import WorkloadScheduler

    eng = BackgroundTaskEngine(":memory:")
    tid = eng.create("index", "research", "Re-index workspace")

    sched = WorkloadScheduler(ProfileEngine())
    # Force voice interactive pause
    from jarvis.resources.models import CpuInfo, HardwareSnapshot, MemoryInfo

    sched.update(
        HardwareSnapshot("t", "Windows", "11", CpuInfo("i5", "x64", 8, 12, 20.0), MemoryInfo(15.6, 5.0, 10.6, 68.0)),
        voice_active=True,
    )

    executed: list[str] = []

    async def dummy_runner(task_id, engine, report):
        executed.append(task_id)
        return {"ok": True}

    runner = TaskRunner(eng, max_concurrent=2, workload_scheduler=sched)
    runner.set_runner(dummy_runner)
    await runner.tick()
    assert executed == []  # Deferred without dropping queued task!
    assert eng.get_task(tid)["status"] == "queued"

    # Now switch to idle -> queued task runs cleanly
    sched.update(
        HardwareSnapshot("t", "Windows", "11", CpuInfo("i5", "x64", 8, 12, 20.0), MemoryInfo(15.6, 5.0, 10.6, 68.0)),
        voice_active=False,
        intensive_requested=True,
    )
    await runner.tick()
    await asyncio.sleep(0.05)
    assert executed == [tid]


def test_gateway_resources_action_and_wiring(store: Store) -> None:
    from fastapi.testclient import TestClient

    from jarvis.config import PORT
    from jarvis.gateway import Hub, create_app
    from jarvis.resources.models import SoftwareInventory

    hub = Hub("t" * 32, store=store)
    # Keep scan instant in test
    fake_inv = SoftwareInventory(scanned_at="2026-11-29T00:00:00Z", ollama_running=True)
    hub.rm.scan_software = lambda force=False, max_age_s=30.0: fake_inv  # type: ignore[method-assign]

    assert hub.router._rm is hub.rm
    assert hub.orchestrator._rm is hub.rm
    assert hub.orchestrator._ladder is hub.ladder
    assert hub.bg_runner._workload_scheduler is hub.rm.scheduler
    assert hub.agents._workload_scheduler is hub.rm.scheduler
    assert hub.scheduler._workload_scheduler is hub.rm.scheduler

    headers = {"origin": f"http://127.0.0.1:{PORT}", "host": f"127.0.0.1:{PORT}"}
    with TestClient(create_app(hub), base_url=f"http://127.0.0.1:{PORT}") as client:
        with client.websocket_connect("/ws", headers=headers) as ws:
            ws.send_json({"type": "hello", "token": "t" * 32})
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            ws.send_json({"type": "resources.action", "action": "set_profile", "profile": "low_resource"})
            while True:
                msg = ws.receive_json()
                if msg["type"] == "resources":
                    break
            assert msg["manual_profile"] == "low_resource"
            assert msg["profile"]["profile"] == "low_resource"
            ws.send_json({"type": "resources.action", "action": "set_profile", "profile": "auto"})
            while True:
                msg2 = ws.receive_json()
                if msg2["type"] == "resources":
                    break
            assert msg2["manual_profile"] is None
