"""Guarded auto-update for git checkouts.

    update.mode: auto      (default) check on start; fast-forward only when safe
    update.mode: notify    check and report only
    update.mode: off       never touch the network
    update.channel: stable latest release tag (falls back to the branch when no tags exist)
    update.channel: main   tip of the current branch

Safety guards for an automatic update:
  * git checkout only (zip / Docker / Kaggle installs are skipped)
  * tracked files must be clean (local edits are never overwritten)
  * fast-forward only (never merges or rebases over local commits)
  * dependency manifests must be unchanged (else: "run `duborchestra update`")
  * post-update self-check; automatic rollback if the new code fails to import
  * never while a job is running: `job_lock()` marks an active job and auto_update()
    returns status "busy" until it is released - updates only happen before a new job

Nothing here touches config.yaml, workdir outputs or model weights.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .utils import load_json, save_json

STATE_NAME = ".update_state.json"
LOCK_NAME = ".job.lock"
LAST_RESULT: dict | None = None
_JOB_DEPTH = 0
_JOB_MUTEX = threading.Lock()

DEPS_FILES = ("pyproject.toml", "requirements.txt")


# ---------------------------------------------------------------- job lock
def job_lock_path(root: Path | str | None = None) -> Path:
    return Path(root or project_root()) / LOCK_NAME


def _pid_alive(pid: int) -> bool:
    try:
        pid = int(pid)
        if pid <= 0:
            return False
        if sys.platform == "win32":
            import ctypes

            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return bool(ok) and code.value == 259           # STILL_ACTIVE
        os.kill(pid, 0)
        return True
    except Exception:  # noqa: BLE001
        return False


def is_job_running(root: Path | str | None = None) -> bool:
    """True while a dubbing job is active (this process or another one holding the lock file)."""
    with _JOB_MUTEX:
        if _JOB_DEPTH > 0:
            return True
    p = job_lock_path(root)
    try:
        if not p.exists():
            return False
        data = load_json(p) or {}
        pid = int(data.get("pid") or 0)
        if pid and (pid == os.getpid() or _pid_alive(pid)):
            return True
        try:
            p.unlink()                                      # stale lock from a dead process
        except OSError:
            pass
        return False
    except Exception:  # noqa: BLE001
        return False


@contextmanager
def job_lock(root: Path | str | None = None):
    """Mark a job as running for its whole duration. Auto-update refuses to run meanwhile."""
    global _JOB_DEPTH
    p = job_lock_path(root)
    with _JOB_MUTEX:
        _JOB_DEPTH += 1
        if _JOB_DEPTH == 1:
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                save_json(p, {"pid": os.getpid(), "started": time.time()})
            except Exception:  # noqa: BLE001
                pass
    try:
        yield p
    finally:
        with _JOB_MUTEX:
            _JOB_DEPTH = max(0, _JOB_DEPTH - 1)
            if _JOB_DEPTH == 0:
                try:
                    p.unlink()
                except OSError:
                    pass


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _env_disabled() -> bool:
    return bool(os.environ.get("DUBORCHESTRA_NO_UPDATE"))


def _git(root: Path, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess:
    exe = shutil.which("git") or "git"
    return subprocess.run([exe, "-C", str(root), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def is_git_checkout(root: Path | str) -> bool:
    root = Path(root)
    if not (root / ".git").exists() or not shutil.which("git"):
        return False
    try:
        r = _git(root, "rev-parse", "--is-inside-work-tree", timeout=5)
        return r.returncode == 0 and r.stdout.strip() == "true"
    except Exception:  # noqa: BLE001
        return False


def _fingerprint(root: Path, rev: str | None = None) -> str:
    """Hash of the dependency manifests at `rev` (or the working tree when rev is None)."""
    h = hashlib.sha256()
    for name in DEPS_FILES:
        if rev is None:
            p = Path(root) / name
            data = p.read_bytes() if p.exists() else b""
        else:
            r = _git(root, "show", f"{rev}:{name}", timeout=10)
            data = (r.stdout or "").encode("utf-8") if r.returncode == 0 else b""
        data = data.replace(b"\r\n", b"\n")     # Windows checkouts may be CRLF; compare content only
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()


def _pick_latest_tag(text: str) -> str | None:
    """From `git ls-remote --tags --refs` output pick the highest semver-looking tag."""
    best: tuple[tuple[int, ...], str] | None = None
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[1].startswith("refs/tags/"):
            continue
        tag = parts[1][len("refs/tags/"):]
        m = re.match(r"^v?(\d+(?:\.\d+)*)$", tag)
        if not m:
            continue
        key = tuple(int(x) for x in m.group(1).split("."))
        if best is None or key > best[0]:
            best = (key, tag)
    return best[1] if best else None


def _base_result() -> dict:
    return {"status": "error", "local": None, "remote": None, "behind": 0, "ahead": 0, "deps_changed": False,
            "channel": None, "branch": None, "tag": None, "message": ""}


def check(root: Path | str | None = None, cfg=None, do_fetch: bool = True) -> dict:
    """Compare the local checkout with the update channel (read-only: fetch only)."""
    root = Path(root or project_root())
    out = _base_result()
    if not is_git_checkout(root):
        out.update(status="not_git", message="not a git checkout - update by re-downloading / rebuilding")
        return out
    try:
        local = _git(root, "rev-parse", "HEAD").stdout.strip()
        branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() or "main"
    except Exception as exc:  # noqa: BLE001
        out.update(status="error", message=f"git failed: {exc}")
        return out
    remote = str(cfg.get("update.remote", "origin")) if cfg is not None else "origin"
    channel = str(cfg.get("update.channel", "stable")) if cfg is not None else "stable"
    out.update(local=local, branch=branch, channel=channel)
    if not do_fetch:
        return out
    if _git(root, "remote", "get-url", remote).returncode != 0:
        out.update(status="no_remote", message=f"no git remote '{remote}' - push the repo to GitHub to enable auto-update")
        return out

    target = None
    try:
        if channel == "stable":
            tags = _git(root, "ls-remote", "--tags", "--refs", remote, timeout=25)
            if tags.returncode != 0:
                out.update(status="offline", message="cannot reach remote")
                return out
            tag = _pick_latest_tag(tags.stdout)
            if tag:
                out["tag"] = tag
                target = f"refs/tags/{tag}"
        if target is None:
            target = f"refs/heads/{branch if branch not in ('HEAD', '') else 'main'}"
        f = _git(root, "fetch", "--no-tags", remote, target, timeout=40)
        if f.returncode != 0:
            lines = ((f.stderr or "") + "\n" + (f.stdout or "")).strip().splitlines()
            out.update(status="offline", message=lines[-1][:160] if lines else "fetch failed")
            return out
        remote_sha = _git(root, "rev-parse", "FETCH_HEAD^{commit}").stdout.strip()
    except subprocess.TimeoutExpired:
        out.update(status="offline", message="remote timed out")
        return out
    except Exception as exc:  # noqa: BLE001
        out.update(status="error", message=str(exc)[:160])
        return out

    out["remote"] = remote_sha
    if not remote_sha or remote_sha == local:
        out.update(status="up_to_date", message="already up to date")
        return out
    lr = (_git(root, "rev-list", "--left-right", "--count", f"{local}...{remote_sha}").stdout or "").split()
    ahead, behind = (int(lr[0]), int(lr[1])) if len(lr) == 2 else (0, 0)
    out.update(behind=behind, ahead=ahead, deps_changed=_fingerprint(root) != _fingerprint(root, remote_sha))
    if behind == 0:
        out.update(status="up_to_date", message="local is ahead of the update channel")
    elif ahead == 0:
        msg = f"{behind} new commit(s) available"
        if out["deps_changed"]:
            msg += " - dependencies changed, run `duborchestra update`"
        out.update(status="update_available", message=msg)
    else:
        out.update(status="diverged", message="local commits ahead of remote - not touching it")
    return out


def self_check(root: Path | str) -> bool:
    """Import the freshly updated code in a subprocess; False -> caller rolls back."""
    pkg = Path(root) / "duborchestra"
    if not (pkg / "pipeline.py").exists():
        return True
    mods = ["duborchestra", "duborchestra.pipeline", "duborchestra.stages.render", "duborchestra.cli"]
    for extra in ("update.py", "hardware.py"):
        if (pkg / extra).exists():
            mods.append("duborchestra." + extra[:-3])
    try:
        r = subprocess.run([sys.executable, "-c", "import " + ", ".join(mods)], cwd=str(root),
                           capture_output=True, text=True, timeout=120)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _apply(root: Path, cfg, manual: bool) -> dict:
    res = check(root, cfg, do_fetch=True)
    if res["status"] != "update_available":
        return res
    st = _git(root, "status", "--porcelain", "--untracked-files=no")
    if (st.stdout or "").strip():
        msg = "local edits in tracked files - commit or stash them first" if manual \
            else "local edits in tracked files - auto-update skipped"
        res.update(status="dirty", message=msg)
        return res
    if not manual and res["deps_changed"]:
        res.update(status="needs_manual", message="update changes dependencies - run `duborchestra update`")
        return res

    prev = res["local"]
    m = _git(root, "merge", "--ff-only", "FETCH_HEAD", timeout=30)
    if m.returncode != 0:
        lines = ((m.stderr or "") + "\n" + (m.stdout or "")).strip().splitlines()
        res.update(status="error", message="fast-forward failed: " + (lines[-1][:140] if lines else "unknown"))
        return res

    if manual and res.get("deps_changed"):
        pip = subprocess.run([sys.executable, "-m", "pip", "install", "-e", "."], cwd=str(root),
                             capture_output=True, text=True, timeout=1800)
        if pip.returncode != 0:
            _git(root, "reset", "--hard", prev, timeout=30)
            res.update(status="rolled_back", message="dependency install failed - rolled back to " + prev[:7])
            return res

    if not self_check(root):
        _git(root, "reset", "--hard", prev, timeout=30)
        res.update(status="rolled_back", message="self-check failed - rolled back to " + prev[:7])
        return res

    res.update(status="updated", applied=True, previous=prev)
    res["message"] = f"updated {prev[:7]} -> {str(res.get('remote'))[:7]}"
    return res


def _state_path(cfg) -> Path:
    wd = cfg.get("workdir", "work") if cfg is not None else "work"
    return Path(wd) / STATE_NAME


def _load_state(cfg) -> dict:
    try:
        p = _state_path(cfg)
        if p.exists():
            return load_json(p) or {}
    except Exception:  # noqa: BLE001
        pass
    return {}


def _save_state(cfg, state: dict) -> None:
    try:
        p = _state_path(cfg)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_json(p, state)
    except Exception:  # noqa: BLE001
        pass


def auto_update(cfg=None, root: Path | str | None = None, force: bool = False) -> dict:
    """Run the guarded auto-update (throttled by update.interval_hours unless force=True)."""
    global LAST_RESULT
    root = Path(root or project_root())
    mode = str(cfg.get("update.mode", "auto") if cfg is not None else "auto").strip().lower()
    if _env_disabled() or mode == "off":
        LAST_RESULT = {"status": "disabled", "message": "auto-update is off"}
        return LAST_RESULT
    if not is_git_checkout(root):
        LAST_RESULT = {"status": "not_git", "message": "not a git checkout - update by re-downloading / rebuilding"}
        return LAST_RESULT
    if is_job_running(root):
        LAST_RESULT = {"status": "busy", "message": "a job is running - update deferred until before the next job"}
        return LAST_RESULT

    now = time.time()
    interval = float(cfg.get("update.interval_hours", 24) if cfg is not None else 24) * 3600.0
    state = _load_state(cfg)
    if not force and state.get("checked_at") and (now - float(state["checked_at"])) < interval:
        res = dict(state.get("result") or {"status": "up_to_date", "message": "cached"})
        res["cached"] = True
        LAST_RESULT = res
        return res

    res = check(root, cfg, do_fetch=True) if mode == "notify" else _apply(root, cfg, manual=False)
    res["checked_at"] = now
    _save_state(cfg, {"checked_at": now, "result": res})
    LAST_RESULT = res
    return res


def manual_update(cfg=None, root: Path | str | None = None) -> dict:
    """`duborchestra update`: pull, reinstall dependencies if needed, self-check, rollback on failure."""
    global LAST_RESULT
    root = Path(root or project_root())
    if is_job_running(root):
        LAST_RESULT = {"status": "busy", "message": "a job is running - finish it before updating"}
        return LAST_RESULT
    res = _apply(root, cfg, manual=True)
    res["checked_at"] = time.time()
    if cfg is not None and res.get("status") != "not_git":
        _save_state(cfg, {"checked_at": res["checked_at"], "result": res})
    LAST_RESULT = res
    return res


def get_last_result() -> dict | None:
    return LAST_RESULT
