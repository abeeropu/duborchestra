"""YouTube link import — the ONLY link source DubOrchestra accepts.

Other social sites (Facebook, Instagram, TikTok, X, ...) are rejected before yt-dlp is ever
called. yt-dlp is a local, open-source downloader (pip package, no API key, no account).

    python -m duborchestra fetch <youtube-url> [--config config.yaml] [--force]

Rules:
  * YouTube hosts only: youtube.com / m.youtube.com / music.youtube.com / youtu.be /
    youtube-nocookie.com, as watch, shorts, live or embed links;
  * one video per link — playlists, channels and live streams are rejected;
  * best quality as YouTube serves it (resolution, fps), merged to mp4 with ffmpeg;
    never downscaled, never upscaled (`import.max_height: 0` = highest offered);
  * the file keeps its resolution / aspect ratio / orientation / fps through the pipeline;
  * on Kaggle / Colab (datacenter IPs) YouTube often refuses with a bot check — upload the
    video file instead (mostly advised).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import deps

ALLOWED_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
    "youtu.be", "www.youtu.be",
    "youtube-nocookie.com", "www.youtube-nocookie.com", "m.youtube-nocookie.com",
}
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
_MEDIA_SUFFIXES = (".mp4", ".mkv", ".webm", ".mov")


class LinkRejected(ValueError):
    """The pasted link is not an allowed single YouTube video."""


def validate_url(url: str) -> str:
    """Return the canonical `https://www.youtube.com/watch?v=<id>` URL, or raise LinkRejected."""
    raw = str(url or "").strip()
    if not raw:
        raise LinkRejected("Paste a YouTube video link first.")
    if "://" not in raw:
        raw = "https://" + raw
    try:
        u = urlparse(raw)
        host = (u.hostname or "").lower()
    except ValueError:
        raise LinkRejected("That does not look like a link.") from None
    if u.scheme not in ("http", "https"):
        raise LinkRejected("Only http(s) links are supported.")
    if host not in ALLOWED_HOSTS:
        raise LinkRejected(
            "Only YouTube links are supported - Facebook, Instagram, TikTok and other sites are not allowed."
        )
    path = u.path or "/"
    q = parse_qs(u.query)
    vid = None
    if host.endswith("youtu.be"):
        seg = [p for p in path.split("/") if p]
        vid = seg[0] if seg else None
    elif path in ("/watch", "/watch/"):
        vid = (q.get("v") or [None])[0]
    elif path.startswith(("/shorts/", "/live/", "/embed/", "/v/")):
        seg = [p for p in path.split("/") if p]
        vid = seg[1] if len(seg) >= 2 else None
    if not vid:
        if path.startswith("/playlist") or "list" in q:
            raise LinkRejected("Playlist links are not supported - paste a single video link.")
        raise LinkRejected("That is not a single YouTube video link (open the video and copy its URL).")
    if not _VIDEO_ID.match(vid):
        raise LinkRejected("That YouTube video id looks invalid.")
    return f"https://www.youtube.com/watch?v={vid}"


_ERROR_RULES: list[tuple[tuple[str, ...], str]] = [
    (("sign in to confirm you're not a bot", "confirm you’re not a bot", "sign in to confirm",
      "not a bot", "confirm you are not a bot"),
     "YouTube refused this machine's IP with a bot check. On Kaggle/Colab upload the video file instead; "
     "on a PC try again later."),
    (("private video", "this video is private"),
     "This video is private - only public or unlisted videos can be imported."),
    (("age-restricted", "confirm your age", "inappropriate for some users"),
     "Age-restricted videos need a signed-in account - not supported."),
    (("members-only", "join this channel"),
     "Members-only videos are not supported."),
    (("is live", "live event", "premieres in", "this live stream", "live stream recording is not available"),
     "Live streams are not supported - import the video after the stream has ended."),
    (("available in your country", "blocked it in your country", "geo-restricted", "not available in your region"),
     "This video is geo-blocked from this machine's location."),
    (("video unavailable", "this video is unavailable", "removed by the uploader",
      "account associated with this video has been terminated"),
     "This video is unavailable (removed or blocked)."),
    (("unsupported url", "no video formats found", "requested format is not available"),
     "YouTube did not return a downloadable video for this link."),
    (("urlopen error", "timed out", "getaddrinfo", "proxyerror", "network is unreachable",
      "connection reset", "connection refused", "temporary failure in name resolution"),
     "Network error while contacting YouTube - check the connection and retry."),
]


def human_error(text: str) -> str:
    """Map yt-dlp's stderr to a plain-language message for the UI console."""
    t = (text or "").lower()
    for needles, msg in _ERROR_RULES:
        if any(n in t for n in needles):
            return msg
    return "Import failed - see the log above for yt-dlp's message."


def build_command(url: str, out_dir: str | os.PathLike, max_height: int = 0) -> list[str]:
    """yt-dlp command: best video+audio merged to mp4, progress every 2 s, final path printed."""
    cap = int(max_height or 0)
    if cap > 0:
        fmt = f"bv*[height<=?{cap}]+ba/b[height<=?{cap}]/bv*+ba/b"
    else:
        fmt = "bv*+ba/b"
    return [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist", "--newline", "--progress", "--progress-delta", "2",
        "--merge-output-format", "mp4",
        "-f", fmt, "-S", "res,fps,ext:mp4:m4a",
        "-o", str(Path(out_dir) / "source.%(ext)s"),
        "--print", "after_move:IMPORTED=%(filepath)s",
        url,
    ]


def _run_stream(cmd: list[str], on_line, cwd=None) -> int:
    """Run a command, forward every output line to `on_line`, return the exit code."""
    kw: dict = {}
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", bufsize=1, cwd=cwd, **kw,
    )
    try:
        for line in proc.stdout:
            on_line(line.rstrip("\r\n"))
        rc = proc.wait()
    except BaseException:
        proc.kill()
        raise
    finally:
        try:
            proc.stdout.close()
        except Exception:  # noqa: BLE001
            pass
    return rc


def _pip(args: list[str], log=print, pip_runner=None) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "-q", *args]
    log(f"[fetch] pip {' '.join(args)}")
    try:
        r = (pip_runner or subprocess.run)(cmd, capture_output=True, text=True, timeout=900)
    except Exception as exc:  # noqa: BLE001
        log(f"[fetch] pip failed: {exc}")
        return False
    return getattr(r, "returncode", 1) == 0


def _existing(out_dir: Path) -> Path | None:
    for suf in _MEDIA_SUFFIXES:
        p = out_dir / f"source{suf}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def _result(path: Path, canon: str, vid: str, log=print, upgraded: bool = False) -> dict:
    out = {"ok": True, "path": str(path), "url": canon, "id": vid, "error": None, "upgraded": upgraded,
           "width": None, "height": None, "fps": None, "duration": None}
    try:
        from .utils.ffmpeg import probe
        info = probe(path)
        out.update({"width": info.get("width"), "height": info.get("height"),
                    "fps": info.get("fps"), "duration": info.get("duration")})
        log(f"[fetch] saved {path}")
        log(f"[fetch] source {info.get('width')}x{info.get('height')}  "
            f"{(info.get('fps') or 0):.3f} fps  {(info.get('duration') or 0):.1f} s")
    except Exception as exc:  # noqa: BLE001 - ffprobe missing/broken must not fail the import
        log(f"[fetch] saved {path} (could not probe: {exc})")
    return out


def fetch(
    url: str,
    workdir: str | os.PathLike = "work",
    log=print,
    runner=None,
    pip_runner=None,
    max_height: int = 0,
    force: bool = False,
    upgrade: bool = True,
) -> dict:
    """Download one YouTube video into `<workdir>/imports/<video_id>/source.<ext>`.

    Never raises for bad links / network / YouTube errors: returns
    {"ok": bool, "path": str|None, "error": str|None, "rejected": bool, "id": str|None, ...}.
    On failure the yt-dlp output is retried once after `pip install -U yt-dlp` (sites change).
    """
    try:
        canon = validate_url(url)
    except LinkRejected as exc:
        log(f"[fetch] rejected: {exc}")
        return {"ok": False, "path": None, "url": str(url or ""), "id": None, "error": str(exc),
                "rejected": True, "upgraded": False}
    vid = parse_qs(urlparse(canon).query)["v"][0]
    out_dir = Path(workdir or "work") / "imports" / vid
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force:
        existing = _existing(out_dir)
        if existing:
            log(f"[fetch] already downloaded: {existing}")
            return _result(existing, canon, vid, log)

    real = runner is None
    if real and not deps.is_installed("yt_dlp"):
        _pip(["yt-dlp"], log, pip_runner)
    cmd = build_command(canon, out_dir, max_height)
    lines: list[str] = []

    def on_line(ln: str) -> None:
        lines.append(ln)
        log(ln)

    log(f"[fetch] {canon}")
    rc = (runner or _run_stream)(cmd, on_line)
    upgraded = False
    if rc != 0 and upgrade:
        log("[fetch] download failed - updating yt-dlp and retrying once")
        if _pip(["-U", "yt-dlp"], log, pip_runner):
            upgraded = True
            lines.clear()
            rc = _run_stream(cmd, on_line) if real else runner(cmd, on_line)
    path = _existing(out_dir)
    if rc == 0 and path:
        return _result(path, canon, vid, log, upgraded)
    err = human_error("\n".join(lines[-40:]))
    log(f"[fetch] error: {err}")
    return {"ok": False, "path": None, "url": canon, "id": vid, "error": err, "rejected": False,
            "upgraded": upgraded, "log": "\n".join(lines[-40:])}
