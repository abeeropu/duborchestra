"""Import preflight + clean self-heal (standard library only, never imports numpy/pandas/gradio itself).

Notebook hosts (Colab / Kaggle) ship a preinstalled Python stack. pip can leave one of those
libraries half-upgraded - for example numpy 2.5 .py files next to an older compiled core, which
makes pandas' `from numpy import ma` fail with:

    AttributeError: 'numpy.ufunc' object has no attribute '__qualname__'

This module verifies the imports the app needs in the target interpreter (a subprocess, so a
broken library cannot crash the caller) and, when one fails, deletes every on-disk copy of the
library named in the traceback and installs it fresh.

Runnable on its own in a clean process (quickstart.py runs it before the app process starts):

    python -c "<drops cwd from sys.path>; from duborchestra.preflight import cli; raise SystemExit(cli(sys.argv[1:]))" [app args]
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


# ------------------------------------------------------------------ what to check
def modules_for(argv) -> tuple[str, ...]:
    """Imports that must work before the app starts: numpy always, pandas + gradio for the UI."""
    args = list(argv or [])
    cmd = args[0] if args else "ui"
    mods = ["numpy", "numpy.ma"]
    if cmd == "ui":
        mods += ["pandas", "gradio"]
    return tuple(mods)


# ------------------------------------------------------------------ probing
def probe(py, modules, timeout: float = 300.0) -> tuple[bool, str]:
    """(ok, stderr) of `python -c "import m1, m2, ..."` in `py`."""
    try:
        r = subprocess.run([str(py), "-c", "import " + ", ".join(modules)],
                           capture_output=True, text=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    if r.returncode == 0:
        return True, ""
    return False, ((r.stderr or "") + "\n" + (r.stdout or "")).strip()


def site_dirs(py) -> list[Path]:
    """Every site-packages / dist-packages directory the interpreter `py` imports from."""
    code = ("import json, site, sys, sysconfig\n"
            "d = [p for p in sys.path if p.endswith(('site-packages', 'dist-packages'))]\n"
            "for k in ('purelib', 'platlib'):\n"
            "    p = sysconfig.get_paths().get(k)\n"
            "    if p:\n"
            "        d.append(p)\n"
            "try:\n"
            "    d += list(site.getsitepackages())\n"
            "except Exception:\n"
            "    pass\n"
            "try:\n"
            "    u = site.getusersitepackages()\n"
            "    if u:\n"
            "        d.append(u)\n"
            "except Exception:\n"
            "    pass\n"
            "print(json.dumps(sorted({p for p in d if p})))\n")
    try:
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=60)
        return [Path(p) for p in json.loads(r.stdout or "[]")]
    except Exception:  # noqa: BLE001
        return []


def dist_files(py, dist: str) -> list[str]:
    """Relative file list of an installed distribution (importlib.metadata), or [] when unknown."""
    code = ("import json, importlib.metadata as m\n"
            "try:\n"
            "    print(json.dumps([str(f) for f in (m.distribution(%r).files or [])]))\n"
            "except Exception:\n"
            "    print('[]')\n" % dist)
    try:
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=60)
        return list(json.loads(r.stdout or "[]"))
    except Exception:  # noqa: BLE001
        return []


def dist_for(py, module: str) -> str | None:
    """The pip distribution that provides top-level import `module`, or None when unknown.

    Dotted names (e.g. 'google.protobuf') are resolved inside namespace trees: the top-level name maps
    to several distributions there, so the one whose file list contains the subpackage wins.
    """
    code = ("import json, importlib.metadata as m\n"
            "mod = %r\n"
            "try:\n"
            "    pd = m.packages_distributions()\n"
            "    top = mod.split('.')[0]\n"
            "    cands = list(dict.fromkeys(list(pd.get(mod) or []) + list(pd.get(top) or [])))\n"
            "    pick = cands[0] if cands else None\n"
            "    if len(cands) > 1 and '.' in mod:\n"
            "        pref = mod.replace('.', '/') + '/'\n"
            "        for d in cands:\n"
            "            try:\n"
            "                files = [str(f).replace('\\\\', '/') for f in (m.distribution(d).files or [])]\n"
            "            except Exception:\n"
            "                files = []\n"
            "            if any(f.startswith(pref) for f in files):\n"
            "                pick = d\n"
            "                break\n"
            "    print(json.dumps(pick))\n"
            "except Exception:\n"
            "    print('null')\n" % module)
    try:
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=60)
        val = json.loads(r.stdout or "null")
        return str(val) if val else None
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ traceback -> culprit
def _module_of_frame(frame_path: str) -> str:
    """Import name of a site-packages frame: 'numpy' for a regular package, 'google.protobuf' (dotted) when
    the top-level folder is a shared namespace without __init__.py - deleting a namespace root like
    'google' would wipe unrelated packages (google-auth, google-api-core, ...)."""
    p = Path(frame_path)
    parts = p.parts
    idx = None
    for i, part in enumerate(parts):
        if part in ("site-packages", "dist-packages"):
            idx = i
    if idx is None:
        return ""
    rel = [x for x in parts[idx + 1:] if x not in ("", "/", "\\")]
    dirs = rel[:-1] if rel and rel[-1].endswith(".py") else rel
    if not dirs:
        return ""
    top = dirs[0]
    if top.endswith((".dist-info", ".egg-info", ".pth")) or top in ("__pycache__", "bin", "Scripts"):
        return ""
    try:
        top_dir = Path(*parts[:idx + 1]) / top
        is_namespace = top_dir.is_dir() and not (top_dir / "__init__.py").exists()
    except OSError:
        is_namespace = False
    if is_namespace and len(dirs) >= 2:
        return f"{top}.{dirs[1]}"
    return top


def candidate_packages(stderr: str) -> list[str]:
    """Import names from a failed-import traceback, most likely culprit first.

    `No module named 'x'` comes first, then the deepest site-packages frame (where the error was
    raised - e.g. numpy/ma/core.py -> "numpy"), then the frames above it. Frames inside a namespace
    package (google/protobuf/...) yield the dotted subpackage ("google.protobuf"), never the shared root.
    """
    text = stderr or ""
    missing = [m.group(1) for m in re.finditer(r"No module named '([A-Za-z_]\w*)", text)]
    frames: list[str] = []
    for m in re.finditer(r'File "([^"]*(?:site-packages|dist-packages)[/\\][^"]+)"', text):
        top = _module_of_frame(m.group(1))
        if top:
            frames.append(top)
    out: list[str] = []
    for n in [*reversed(missing), *reversed(frames)]:
        if n and n not in out:
            out.append(n)
    return out


# ------------------------------------------------------------------ clean reinstall
def remove_package_files(py, dist: str, module: str | None = None,
                         site_dirs_override: list[Path] | None = None, files: list[str] | None = None) -> list[str]:
    """Delete every on-disk copy of a distribution (package dirs, shared-lib dirs, dist-info)."""
    dirs = [Path(d) for d in (site_dirs_override if site_dirs_override is not None else site_dirs(py))]
    if files is None:
        files = dist_files(py, dist)
    files = [str(rel).replace("\\", "/") for rel in (files or [])]
    fset = set(files)
    entries: set[str] = set()
    for rel in files:
        top = rel.split("/")[0]
        if not top or top in ("..", ".", "bin", "Scripts", "include", "share", "lib", "lib64"):
            continue
        if f"{top}/__init__.py" in fset:
            entries.add(top)                    # regular package: the whole top-level folder is ours
            continue
        # no <top>/__init__.py in this distribution: if it lives inside a namespace tree (google/protobuf/...)
        # delete only its own concrete package, never the shared namespace folder
        sub = None
        for f in files:
            parts = f.split("/")
            if parts[0] == top and len(parts) >= 3 and parts[-1] == "__init__.py":
                cand = "/".join(parts[:-1])
                if sub is None or cand.count("/") < sub.count("/"):
                    sub = cand
        entries.add(sub or top)
    if module:
        parts = [p for p in str(module).split(".") if p]
        if len(parts) > 1:
            entries.add("/".join(parts[:2]))
        elif parts:
            entries.add(parts[0])
    norm = re.sub(r"[-_.]+", "_", dist).lower()
    removed: list[str] = []
    for d in dirs:
        if not d.is_dir():
            continue
        for name in sorted(entries):
            p = d / name
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
                removed.append(str(p))
            elif p.exists():
                try:
                    p.unlink()
                    removed.append(str(p))
                except OSError:
                    pass
        for pat in (f"{norm}-*.dist-info", f"{norm}-*.egg-info", f"{dist}-*.dist-info"):
            for p in d.glob(pat):
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    try:
                        p.unlink()
                    except OSError:
                        pass
                removed.append(str(p))
    return removed


def pip_repair(py, spec: str, log=print, timeout: float = 1800.0) -> bool:
    log(f"[setup] repairing: pip install --upgrade {spec}")
    try:
        r = subprocess.run([str(py), "-m", "pip", "install", "--no-cache-dir", "--upgrade", spec],
                           capture_output=True, text=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        log(f"[setup] repair failed for {spec}: {exc}")
        return False
    if r.returncode != 0:
        tail = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
        log(f"[setup] repair failed for {spec}: {tail[-1][:200] if tail else 'unknown error'}")
        return False
    return True


def heal(py, modules, log=print, max_rounds: int = 4, probe_fn=None, installer=None,
         healed: list[str] | None = None) -> tuple[bool, str]:
    """Make sure `modules` import cleanly in `py`; cleanly reinstall a library that fails to import.

    Returns (ok, last_stderr). `healed` collects the distributions that were reinstalled.
    probe_fn/installer are injectable for tests.
    """
    probe_fn = probe_fn or probe
    ok, err = probe_fn(py, modules)
    if ok:
        return True, ""
    tried: set[str] = set()
    for _ in range(max_rounds):
        cands = [c for c in candidate_packages(err) if c not in tried]
        if not cands:
            break
        top = cands[0]
        tried.add(top)
        dist = dist_for(py, top) or top
        log(f"[setup] preflight: `import {top}` fails here - cleanly reinstalling {dist} ...")
        remove_package_files(py, dist, top)
        if installer is None:
            if not pip_repair(py, dist, log):
                continue
        else:
            installer(dist)
        if healed is not None:
            healed.append(dist)
        ok, err = probe_fn(py, modules)
        if ok:
            log(f"[setup] preflight: fixed by reinstalling {dist}")
            return True, ""
    return False, err


def cli(argv=None, log=print) -> int:
    """`python -c ...from duborchestra.preflight import cli... <app args>`: heal, then exit 0/1."""
    args = list(sys.argv[1:] if argv is None else argv)
    ok, err = heal(sys.executable, modules_for(args), log=log)
    if not ok:
        tail = ((err or "").strip().splitlines() or ["unknown error"])[-1][:240]
        log(f"[setup] preflight: imports still fail: {tail}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
