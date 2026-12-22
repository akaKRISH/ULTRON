"""Windows Task Scheduler automatic startup for JARVIS (per-user logon trigger, 20s delay, no admin)."""

from __future__ import annotations

import getpass
import logging
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from .config import ROOT

log = logging.getLogger(__name__)

TASK_NAME = "JARVIS"
STARTUP_DELAY_SECONDS = 20
_LEGACY_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_LEGACY_RUN_NAME = "Jarvis"


def startup_executable() -> Path:
    """Return the absolute Python executable path (preferring pythonw.exe for windowless logon)."""
    exe = Path(sys.executable).resolve()
    if sys.platform == "win32":
        windowless = exe.with_name("pythonw.exe")
        if windowless.is_file():
            return windowless.resolve()
    return exe


def startup_working_dir() -> Path:
    """Return the absolute ULTRON project root directory."""
    return ROOT.resolve()


def startup_arguments() -> str:
    return "-m jarvis --background"


def _creation_flags() -> int:
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        return int(subprocess.CREATE_NO_WINDOW)
    return 0


def _current_user_id() -> str:
    """Return the current Windows user identity (DOMAIN\\User) for per-user Task Scheduler registration."""
    user = os.environ.get("USERNAME") or getpass.getuser()
    domain = os.environ.get("USERDOMAIN") or os.environ.get("COMPUTERNAME") or ""
    if domain and user and "\\" not in user:
        return f"{domain}\\{user}"
    return user


def build_task_xml(
    *,
    exe: Path | None = None,
    workdir: Path | None = None,
    arguments: str | None = None,
    delay_seconds: int = STARTUP_DELAY_SECONDS,
    user_id: str | None = None,
) -> str:
    """Build Windows Task Scheduler v1.2 XML for per-user logon with a 20s delay and no elevation."""
    exe_path = xml_escape(str((exe or startup_executable()).resolve()))
    work_path = xml_escape(str((workdir or startup_working_dir()).resolve()))
    args_str = xml_escape(arguments or startup_arguments())
    uid = xml_escape(user_id if user_id is not None else _current_user_id())
    user_line = f"      <UserId>{uid}</UserId>\n" if uid else ""
    delay = max(0, int(delay_seconds))
    return (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\n'
        "  <RegistrationInfo>\n"
        "    <Description>Start JARVIS personal AI assistant in the system tray at user logon.</Description>\n"
        "  </RegistrationInfo>\n"
        "  <Triggers>\n"
        "    <LogonTrigger>\n"
        "      <Enabled>true</Enabled>\n"
        f"{user_line}"
        f"      <Delay>PT{delay}S</Delay>\n"
        "    </LogonTrigger>\n"
        "  </Triggers>\n"
        '  <Principals>\n'
        '    <Principal id="Author">\n'
        f"{user_line}"
        "      <LogonType>InteractiveToken</LogonType>\n"
        "      <RunLevel>LeastPrivilege</RunLevel>\n"
        "    </Principal>\n"
        "  </Principals>\n"
        "  <Settings>\n"
        "    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n"
        "    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n"
        "    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n"
        "    <AllowHardTerminate>true</AllowHardTerminate>\n"
        "    <StartWhenAvailable>true</StartWhenAvailable>\n"
        "    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\n"
        "    <IdleSettings>\n"
        "      <StopOnIdleEnd>false</StopOnIdleEnd>\n"
        "      <RestartOnIdle>false</RestartOnIdle>\n"
        "    </IdleSettings>\n"
        "    <AllowStartOnDemand>true</AllowStartOnDemand>\n"
        "    <Enabled>true</Enabled>\n"
        "    <Hidden>false</Hidden>\n"
        "    <RunOnlyIfIdle>false</RunOnlyIfIdle>\n"
        "    <WakeToRun>false</WakeToRun>\n"
        "    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n"
        "    <Priority>7</Priority>\n"
        "  </Settings>\n"
        '  <Actions Context="Author">\n'
        "    <Exec>\n"
        f"      <Command>{exe_path}</Command>\n"
        f"      <Arguments>{args_str}</Arguments>\n"
        f"      <WorkingDirectory>{work_path}</WorkingDirectory>\n"
        "    </Exec>\n"
        "  </Actions>\n"
        "</Task>\n"
    )


def _run_schtasks(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["schtasks", *args],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        creationflags=_creation_flags(),
    )


def is_startup_installed(task_name: str | None = None) -> bool:
    """Return True if the per-user Windows Task Scheduler entry exists."""
    if sys.platform != "win32":
        return False
    name = task_name or TASK_NAME
    res = _run_schtasks(["/Query", "/TN", name])
    return res.returncode == 0


def is_ollama_running(base_url: str = "http://127.0.0.1:11434", timeout_s: float = 1.0) -> bool:
    """Return True if an Ollama server is already responding on loopback (never spawns a second one)."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s):
            return True
    except Exception:  # noqa: BLE001
        return False


def _remove_legacy_run_entry() -> None:
    if sys.platform != "win32":
        return
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _LEGACY_RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            try:
                winreg.DeleteValue(key, _LEGACY_RUN_NAME)
            except FileNotFoundError:
                pass
    except OSError:
        pass


def get_startup_status(task_name: str | None = None) -> dict[str, Any]:
    """Inspect current Windows Task Scheduler startup registration and paths."""
    name = task_name or TASK_NAME
    exe = str(startup_executable())
    workdir = str(startup_working_dir())
    args = startup_arguments()
    installed = is_startup_installed(name)
    matches_current = False
    registered_cmd = ""
    registered_workdir = ""

    if installed and sys.platform == "win32":
        q = _run_schtasks(["/Query", "/TN", name, "/XML"])
        if q.returncode == 0 and q.stdout:
            cmd_m = re.search(r"<Command>(.*?)</Command>", q.stdout, re.DOTALL)
            dir_m = re.search(r"<WorkingDirectory>(.*?)</WorkingDirectory>", q.stdout, re.DOTALL)
            delay_m = re.search(r"<Delay>PT(\d+)S</Delay>", q.stdout)
            registered_cmd = cmd_m.group(1).strip() if cmd_m else ""
            registered_workdir = dir_m.group(1).strip() if dir_m else ""
            delay_ok = delay_m is not None and int(delay_m.group(1)) == STARTUP_DELAY_SECONDS
            matches_current = (
                registered_cmd.lower() == exe.lower()
                and registered_workdir.lower() == workdir.lower()
                and delay_ok
            )

    return {
        "supported": sys.platform == "win32",
        "enabled": installed,
        "task_name": name,
        "delay_seconds": STARTUP_DELAY_SECONDS,
        "executable": exe,
        "working_dir": workdir,
        "arguments": args,
        "registered_executable": registered_cmd,
        "registered_working_dir": registered_workdir,
        "matches_current": matches_current,
        "ollama_running": is_ollama_running(),
    }


def install_startup(
    task_name: str | None = None,
    delay_seconds: int = STARTUP_DELAY_SECONDS,
) -> dict[str, Any]:
    """Idempotently register the per-user Windows Task Scheduler logon task (no admin needed)."""
    if sys.platform != "win32":
        raise OSError("Windows Task Scheduler startup is only supported on Windows.")

    name = task_name or TASK_NAME
    xml = build_task_xml(delay_seconds=delay_seconds)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-16", suffix=".xml", delete=False) as tf:
            tf.write(xml)
            tmp_path = Path(tf.name)
        res = _run_schtasks(["/Create", "/TN", name, "/XML", str(tmp_path), "/F"])
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip() or f"schtasks exited with {res.returncode}"
            raise OSError(f"Could not register startup task '{name}': {detail}")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    _remove_legacy_run_entry()
    log.info("Registered Windows startup task %s (delay=%ss)", name, delay_seconds)
    return get_startup_status(name)


def remove_startup(task_name: str | None = None) -> dict[str, Any]:
    """Idempotently remove the Windows Task Scheduler logon task and any legacy Run key."""
    name = task_name or TASK_NAME
    if sys.platform == "win32" and is_startup_installed(name):
        res = _run_schtasks(["/Delete", "/TN", name, "/F"])
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip() or f"schtasks exited with {res.returncode}"
            raise OSError(f"Could not remove startup task '{name}': {detail}")
        log.info("Removed Windows startup task %s", name)
    _remove_legacy_run_entry()
    return get_startup_status(name)


def start_now() -> dict[str, Any]:
    """Start JARVIS in background tray mode now if not already running."""
    from . import tray

    if tray.is_running_copy():
        return {"started": False, "already_running": True, "message": "JARVIS is already running."}

    exe = str(startup_executable())
    workdir = str(startup_working_dir())
    flags = _creation_flags()
    if sys.platform == "win32" and hasattr(subprocess, "DETACHED_PROCESS"):
        flags |= int(subprocess.DETACHED_PROCESS)
    subprocess.Popen(
        [exe, "-m", "jarvis", "--background"],
        cwd=workdir,
        creationflags=flags,
        close_fds=True,
    )
    return {"started": True, "already_running": False, "message": "JARVIS background startup launched."}
