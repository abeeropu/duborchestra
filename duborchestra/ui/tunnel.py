"""Public HTTPS tunnel for the web UI on hosts that cannot expose ports (Kaggle, remote servers).

Uses cloudflared's quick tunnel (open-source client, no account needed):

    cloudflared tunnel --no-autoupdate --url http://127.0.0.1:7860   ->   https://<random>.trycloudflare.com

The binary is downloaded once into <workdir>/tools/ when it is not on PATH.
The tunnel is a plain child process: it dies with the session, and the URL is random per run.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

RELEASES = "https://github.com/cloudflare/cloudflared/releases/latest/download/"
CLOUDFLARED_URLS = {
    ("win32", "amd64"): RELEASES + "cloudflared-windows-amd64.exe",
    ("linux", "x86_64"): RELEASES + "cloudflared-linux-amd64",
    ("linux", "amd64"): RELEASES + "cloudflared-linux-amd64",
    ("linux", "aarch64"): RELEASES + "cloudflared-linux-arm64",
    ("linux", "arm64"): RELEASES + "cloudflared-linux-arm64",
}
# Quick-tunnel hostnames are random (https://<words>.trycloudflare.com); the API host is not a tunnel.
QUICK_URL_RE = re.compile(r"https://(?!(?:api|www)\.)[a-z0-9][a-z0-9-]*\.trycloudflare\.com")


def binary_name() -> str:
    return "cloudflared.exe" if sys.platform == "win32" else "cloudflared"


def download_url(platform_name: str | None = None, machine: str | None = None) -> str | None:
    plat = (platform_name or sys.platform).lower()
    if machine:
        mach = machine.lower()
    elif hasattr(os, "uname"):
        mach = os.uname().machine.lower()
    else:
        import platform as _platform
        mach = _platform.machine().lower()
    if plat.startswith("win"):
        plat = "win32"
    return CLOUDFLARED_URLS.get((plat, mach))


def parse_quick_tunnel_url(text: str) -> str | None:
    m = QUICK_URL_RE.search(text or "")
    return m.group(0) if m else None


def find_cloudflared(workdir: str | os.PathLike | None = None) -> str | None:
    exe = shutil.which("cloudflared")
    if exe:
        return exe
    if workdir:
        p = Path(workdir) / "tools" / binary_name()
        if p.exists():
            return str(p)
    return None


def ensure_cloudflared(workdir: str | os.PathLike, log=print) -> str | None:
    """Path to a cloudflared binary: PATH -> <workdir>/tools -> download once. None on failure."""
    exe = find_cloudflared(workdir)
    if exe:
        return exe
    url = download_url()
    if not url:
        log("[ui] no cloudflared build for this platform - cannot auto-tunnel")
        return None
    dst = Path(workdir) / "tools" / binary_name()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    log(f"[ui] downloading cloudflared (~40 MB) -> {dst}")
    try:
        with urllib.request.urlopen(url, timeout=180) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        if sys.platform != "win32":
            os.chmod(tmp, 0o755)
        tmp.replace(dst)
        return str(dst)
    except Exception as exc:  # noqa: BLE001
        log(f"[ui] cloudflared download failed: {exc}")
        try:
            tmp.unlink()
        except OSError:
            pass
        return None


def start_quick_tunnel(port: int, workdir: str | os.PathLike, log=print,
                       timeout: float = 45.0) -> tuple[str | None, subprocess.Popen | None]:
    """Start `cloudflared tunnel --url http://127.0.0.1:<port>` and return (public_url, proc)."""
    exe = ensure_cloudflared(workdir, log)
    if not exe:
        return None, None
    try:
        kw: dict = {}
        if sys.platform == "win32":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{int(port)}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1, **kw,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"[ui] could not start cloudflared: {exc}")
        return None, None
    found: dict = {"url": None}
    tail: list[str] = []

    def reader() -> None:
        try:
            for line in proc.stdout:
                tail.append(line.rstrip())
                del tail[:-20]
                u = parse_quick_tunnel_url(line)
                if u and not found["url"]:
                    found["url"] = u
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=reader, daemon=True).start()
    deadline = time.time() + timeout
    while time.time() < deadline and found["url"] is None and proc.poll() is None:
        time.sleep(0.2)
    if found["url"]:
        atexit.register(lambda: proc.poll() is None and proc.terminate())
        return found["url"], proc
    log("[ui] cloudflared did not return a public URL" + (f" ({tail[-1][:160]})" if tail else ""))
    try:
        proc.terminate()
    except Exception:  # noqa: BLE001
        pass
    return None, None
