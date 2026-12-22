"""TDD tests for Windows Task Scheduler automatic startup, CLI flags, and single-instance guards."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest


def test_task_xml_contains_logon_trigger_20s_delay_and_absolute_paths():
    from jarvis import startup

    exe = startup.startup_executable()
    workdir = startup.startup_working_dir()
    assert exe.is_absolute()
    assert workdir.is_absolute()

    xml = startup.build_task_xml(exe=exe, workdir=workdir, delay_seconds=20)
    assert "<LogonTrigger>" in xml
    assert "<Delay>PT20S</Delay>" in xml
    assert "<RunLevel>LeastPrivilege</RunLevel>" in xml
    assert "<LogonType>InteractiveToken</LogonType>" in xml
    assert "<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>" in xml
    assert str(exe) in xml
    assert "-m jarvis --background" in xml
    assert str(workdir) in xml


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Task Scheduler is Windows-only")
def test_task_scheduler_install_idempotent_and_remove():
    from jarvis import startup

    test_task = "JarvisTestStartup"
    # Ensure clean slate before and after
    startup.remove_startup(task_name=test_task)
    try:
        assert not startup.is_startup_installed(task_name=test_task)

        status1 = startup.install_startup(task_name=test_task)
        assert status1["enabled"] is True
        assert status1["delay_seconds"] == 20
        assert status1["matches_current"] is True
        assert startup.is_startup_installed(task_name=test_task)

        # Idempotent re-install
        status2 = startup.install_startup(task_name=test_task)
        assert status2["enabled"] is True

        # Idempotent removal
        removed1 = startup.remove_startup(task_name=test_task)
        assert removed1["enabled"] is False
        assert not startup.is_startup_installed(task_name=test_task)

        removed2 = startup.remove_startup(task_name=test_task)
        assert removed2["enabled"] is False
    finally:
        startup.remove_startup(task_name=test_task)


def test_cli_install_and_remove_startup_flags(monkeypatch: pytest.MonkeyPatch, capsys):
    from jarvis import __main__ as entry
    from jarvis import startup

    calls: list[str] = []
    monkeypatch.setattr(startup, "install_startup", lambda: calls.append("install") or {"enabled": True, "task_name": "JARVIS", "delay_seconds": 20})
    monkeypatch.setattr(startup, "remove_startup", lambda: calls.append("remove") or {"enabled": False, "task_name": "JARVIS"})

    monkeypatch.setattr(sys, "argv", ["jarvis", "--install-startup"])
    with pytest.raises(SystemExit) as exc:
        entry.main()
    assert exc.value.code == 0
    assert calls == ["install"]
    assert "enabled" in capsys.readouterr().out.lower()

    monkeypatch.setattr(sys, "argv", ["jarvis", "--remove-startup"])
    with pytest.raises(SystemExit) as exc2:
        entry.main()
    assert exc2.value.code == 0
    assert calls == ["install", "remove"]


def test_background_launch_skips_duplicate_when_already_running(monkeypatch: pytest.MonkeyPatch):
    from jarvis import __main__ as entry
    from jarvis import tray

    monkeypatch.setattr(sys, "argv", ["jarvis", "--background"])
    monkeypatch.setattr(tray, "is_running_copy", lambda: True)
    summoned: list[bool] = []
    monkeypatch.setattr(tray, "summon_running_copy", lambda: summoned.append(True) or True)

    hub_called: list[bool] = []
    monkeypatch.setattr(entry, "Hub", lambda *a, **kw: hub_called.append(True))

    entry.main()
    assert summoned == []
    assert hub_called == []


def test_start_now_does_not_spawn_duplicate_when_running(monkeypatch: pytest.MonkeyPatch):
    from jarvis import startup, tray

    monkeypatch.setattr(tray, "is_running_copy", lambda: True)
    res = startup.start_now()
    assert res["started"] is False
    assert res["already_running"] is True


async def test_gateway_startup_actions_and_integrations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from jarvis import gateway, protocol, startup
    from jarvis.store import Store

    calls: list[str] = []
    monkeypatch.setattr(
        startup,
        "get_startup_status",
        lambda: {
            "supported": True,
            "enabled": "enable" in calls and "disable" not in calls[-1:],
            "task_name": "JARVIS",
            "delay_seconds": 20,
            "executable": "C:/pythonw.exe",
            "working_dir": "C:/ULTRON",
            "arguments": "-m jarvis --background",
            "matches_current": True,
            "ollama_running": True,
        },
    )
    monkeypatch.setattr(startup, "install_startup", lambda: calls.append("enable") or {"enabled": True})
    monkeypatch.setattr(startup, "remove_startup", lambda: calls.append("disable") or {"enabled": False})
    monkeypatch.setattr(startup, "start_now", lambda: calls.append("start_now") or {"started": False, "already_running": True, "message": "JARVIS is already running."})

    store = Store(tmp_path / "jarvis.db")
    hub = gateway.Hub("t" * 32, store=store)
    events: list[dict[str, Any]] = []

    async def fake_broadcast(m: dict[str, Any]) -> None:
        events.append(m)

    hub.broadcast = fake_broadcast  # type: ignore[method-assign]

    class _WS:
        async def send_text(self, _raw: str) -> None:
            pass

    try:
        integ = await hub.integrations()
        assert "startup" in integ

        ws = _WS()
        await hub.handle(ws, protocol.StartupAction(type="startup.action", action="enable"))
        assert calls == ["enable"]
        assert store.get_settings()["background"]["start_at_login"] is True

        await hub.handle(ws, protocol.StartupAction(type="startup.action", action="start_now"))
        assert calls == ["enable", "start_now"]
        assert any(e.get("type") == "notice" for e in events)

        await hub.handle(ws, protocol.StartupAction(type="startup.action", action="disable"))
        assert calls == ["enable", "start_now", "disable"]
        assert store.get_settings()["background"]["start_at_login"] is False
    finally:
        await hub.voice.close()
        hub.clipboard.stop()
        hub.timers.close()
        hub.scheduler.close()
        hub.bg_engine.close()
        await hub.mcp.aclose()
        await hub.router.aclose()
        store.close()
