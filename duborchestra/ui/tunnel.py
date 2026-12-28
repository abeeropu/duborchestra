"""Public HTTPS tunnel for the web UI on hosts that cannot expose ports (Kaggle, remote servers).

Uses cloudflared's quick tunnel (open-source client, no account needed):

    cloudflared tunnel --no-autoupdate --url http://127.0.0.1:7860   ->   https://<random>.trycloudflare.com

The binary is downloaded once into <workdir>/tools/ when it is not on PATH.
The tunnel is a plain child process: it dies with the session, and the URL is random per run.
"""

from __future__ import annotations

import atexit
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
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


# Real cloudflared builds are ~40 MB; anything smaller is a truncated download or an error page.
MIN_BINARY_BYTES = 1024 * 1024


def find_cloudflared(workdir: str | os.PathLike | None = None) -> str | None:
    exe = shutil.which("cloudflared")
    if exe:
        return exe
    if workdir:
        p = Path(workdir) / "tools" / binary_name()
        try:
            # an undersized leftover (aborted download / HTML error page) is ignored so it gets re-downloaded
            if p.exists() and p.stat().st_size >= MIN_BINARY_BYTES:
                return str(p)
        except OSError:
            pass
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
        size = tmp.stat().st_size
        with open(tmp, "rb") as f:
            head = f.read(64).lstrip().lower()
        if size < MIN_BINARY_BYTES or head.startswith(b"<"):
            raise ValueError(f"downloaded file is not a cloudflared binary ({size} bytes)")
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


def probe_tunnel(url: str, timeout: float = 8.0) -> tuple[bool, str]:
    """Request the public URL through Cloudflare's edge.

    Returns (True, "HTTP <code>") when the tunnel actually forwards to the local UI. Cloudflare answers
    "Error 1033 / Argo Tunnel error" with HTTP 530 while the connector is not registered, so a printed URL
    alone does not mean the link works.
    """
    req = urllib.request.Request(url.rstrip("/") + "/", headers={"User-Agent": "duborchestra-tunnel-check"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            code = int(getattr(r, "status", 200) or 200)
            try:
                r.read(256)
            except Exception:  # noqa: BLE001
                pass
        return (200 <= code < 400, f"HTTP {code}")
    except urllib.error.HTTPError as exc:
        return (200 <= int(exc.code) < 400, f"HTTP {exc.code}")
    except Exception as exc:  # noqa: BLE001 - DNS failure, timeout, TLS error, ...
        return (False, f"{type(exc).__name__}: {exc}")


def _looks_like_dns_failure(why: str) -> bool:
    w = (why or "").lower()
    return any(s in w for s in ("name or service not known", "temporary failure in name resolution",
                                "nodename nor servname", "getaddrinfo failed", "no address associated",
                                "errno -2", "errno -3"))


# DNS-over-HTTPS endpoints addressed by IP: they work even when this host's own resolver refuses the
# fresh *.trycloudflare.com hostname (Kaggle/Colab containers cannot resolve it -> Errno -2).
DOH_URLS = (
    "https://1.1.1.1/dns-query?name={host}&type=A",
    "https://8.8.8.8/resolve?name={host}&type=A",
)


def resolve_public(host: str, timeout: float = 5.0) -> str | None:
    """IPv4 of `host` according to public DNS (DoH); None when NXDOMAIN or DoH is unreachable."""
    for tmpl in DOH_URLS:
        req = urllib.request.Request(tmpl.format(host=host), headers={
            "accept": "application/dns-json", "User-Agent": "duborchestra-tunnel-check"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
        except Exception:  # noqa: BLE001
            continue
        for ans in data.get("Answer") or []:
            if isinstance(ans, dict) and ans.get("type") in (1, 5) and ans.get("data"):
                if ans["type"] == 1:
                    return str(ans["data"])
        # CNAME chain without the final A record in this answer: ask again for the target
        for ans in data.get("Answer") or []:
            if isinstance(ans, dict) and ans.get("type") == 5 and ans.get("data"):
                target = str(ans["data"]).rstrip(".")
                if target != host:
                    ip = resolve_public(target, timeout)
                    if ip:
                        return ip
    return None


def _probe_with_ip(host: str, ip: str, timeout: float = 8.0) -> tuple[bool, str]:
    """GET https://<host>/ over a TCP connection to `ip` with SNI/Host = host (bypasses local DNS)."""
    ctx = ssl.create_default_context()
    sock = socket.create_connection((ip, 443), timeout=timeout)
    try:
        ssock = ctx.wrap_socket(sock, server_hostname=host)
    except Exception:  # noqa: BLE001
        sock.close()
        raise
    conn = http.client.HTTPSConnection(host, timeout=timeout)
    conn.sock = ssock
    try:
        conn.request("GET", "/", headers={"Host": host, "User-Agent": "duborchestra-tunnel-check"})
        resp = conn.getresponse()
        code = int(resp.status)
        try:
            resp.read(256)
        except Exception:  # noqa: BLE001
            pass
        return (200 <= code < 400, f"HTTP {code}")
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def _wait_until_reachable(url: str, proc: subprocess.Popen, timeout: float, probe,
                          registered: dict | None = None, resolver=resolve_public,
                          ip_probe=_probe_with_ip) -> tuple[str, str]:
    """Poll the public URL until it answers or cloudflared exits / timeout expires.

    Returns ("ok", why) only when the URL really forwards to the UI. When this host's own DNS cannot
    resolve the fresh hostname (Errno -2 on Kaggle/Colab), the name is resolved through public
    DNS-over-HTTPS and the URL is fetched from that IP (SNI = hostname). "Registered tunnel connection"
    in cloudflared's log alone is NOT enough: the hostname can still be missing from public DNS
    (browser shows DNS_PROBE_FINISHED_NXDOMAIN), so that case ends as ("fail", why).
    """
    deadline = time.time() + max(0.0, timeout)
    why = "not checked"
    host = urllib.parse.urlparse(url).hostname or ""
    while True:
        if proc.poll() is not None:
            return "fail", f"cloudflared exited with code {proc.returncode}"
        ok, why = probe(url)
        if ok:
            return "ok", why
        if host and _looks_like_dns_failure(why):
            ip = resolver(host)
            if ip:
                try:
                    ok2, why2 = ip_probe(host, ip)
                except Exception as exc:  # noqa: BLE001
                    ok2, why2 = False, f"{type(exc).__name__}: {exc}"
                if ok2:
                    return "ok", f"{why2} via DoH {ip} (this host's own DNS cannot resolve it)"
                why = why2
            else:
                why = f"public DNS has no address for {host} (DoH NXDOMAIN) - {why}"
        if time.time() >= deadline:
            return "fail", why
        time.sleep(1.0)


def _log_tail(tail: list[str], log, limit: int = 4) -> None:
    for line in [ln for ln in tail if ln.strip()][-limit:]:
        log(f"[ui] cloudflared: {line[:200]}")


def _terminate(proc: subprocess.Popen) -> None:
    try:
        if proc.poll() is None:
            if sys.platform == "win32":
                # terminate() would only kill the .cmd wrapper; /T kills the whole tree so the stdout pipe closes
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                               capture_output=True, timeout=10)
            else:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                proc.kill()
    except Exception:  # noqa: BLE001
        pass
    try:
        if proc.stdout is not None:
            proc.stdout.close()
    except Exception:  # noqa: BLE001
        pass


def start_quick_tunnel(port: int, workdir: str | os.PathLike, log=print,
                       timeout: float = 45.0, verify_timeout: float = 60.0,
                       probe=probe_tunnel, resolver=resolve_public, ip_probe=_probe_with_ip
                       ) -> tuple[str | None, subprocess.Popen | None]:
    """Start `cloudflared tunnel --protocol http2 --url http://127.0.0.1:<port>` and return (public_url, proc).

    `--protocol http2` (TCP) instead of QUIC (UDP 7844): UDP is throttled/blocked on some hosts (e.g. Kaggle
    notebooks), where cloudflared prints the URL and then never registers the tunnel -> Cloudflare "Error 1033".
    The URL is only returned once it has really been fetched through Cloudflare's edge (so it opens the local
    UI). Kaggle/Colab cannot resolve fresh *.trycloudflare.com names, so the name is resolved via public
    DNS-over-HTTPS and fetched from that IP; if public DNS still has no record for it (the browser would show
    DNS_PROBE_FINISHED_NXDOMAIN), the tunnel is rejected and the cloudflared log tail is printed, so the
    caller can fall back to a Gradio share link.
    """
    exe = ensure_cloudflared(workdir, log)
    if not exe:
        return None, None
    try:
        kw: dict = {}
        if sys.platform == "win32":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [exe, "tunnel", "--no-autoupdate", "--protocol", "http2",
             "--url", f"http://127.0.0.1:{int(port)}"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1, **kw,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"[ui] could not start cloudflared: {exc}")
        return None, None
    found: dict = {"url": None}
    registered: dict = {"ok": False}
    tail: list[str] = []

    def reader() -> None:
        try:
            for line in proc.stdout:
                tail.append(line.rstrip())
                del tail[:-20]
                u = parse_quick_tunnel_url(line)
                if u and not found["url"]:
                    found["url"] = u
                low = line.lower()
                if "registered tunnel connection" in low or "connection registered" in low:
                    registered["ok"] = True
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=reader, daemon=True).start()
    deadline = time.time() + timeout
    while time.time() < deadline and found["url"] is None and proc.poll() is None:
        time.sleep(0.2)
    if found["url"]:
        url = found["url"]
        log(f"[ui] cloudflared printed {url} - checking that it opens the UI...")
        status, why = _wait_until_reachable(url, proc, verify_timeout, probe, registered,
                                            resolver=resolver, ip_probe=ip_probe)
        if status == "ok":
            log(f"[ui] tunnel is reachable ({why})")
            atexit.register(lambda: proc.poll() is None and proc.terminate())
            return url, proc
        extra = ""
        if registered.get("ok") and (_looks_like_dns_failure(why) or "nxdomain" in (why or "").lower()):
            extra = " [cloudflared logged a registered connection, but the hostname is not published in public DNS]"
        log(f"[ui] tunnel URL {url} does not open the UI ({why})"
            + (" - cloudflared is still running" if proc.poll() is None else "") + extra)
        _log_tail(tail, log)
        _terminate(proc)
        return None, None
    log("[ui] cloudflared did not return a public URL" + (f" ({tail[-1][:160]})" if tail else ""))
    _log_tail(tail, log, limit=2)
    _terminate(proc)
    return None, None
