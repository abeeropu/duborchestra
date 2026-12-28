"""Where is the UI running? Decides how the browser reaches it (pure logic, no gradio/network).

    local   -> open http://127.0.0.1:<port> in the local browser
    colab   -> google.colab port proxy (serve_kernel_port_as_window) - no tunnel needed
    kaggle  -> quick tunnel (cloudflared) -> public https URL, fallback gradio share
    remote  -> headless server / pod: print SSH-forward / provider-proxy hint (or tunnel if asked)
"""

from __future__ import annotations

import os
import sys

ENVS = ("local", "colab", "kaggle", "remote")
PLANS = ("browser", "colab-window", "tunnel", "share", "hint")
TUNNEL_MODES = ("auto", "off", "cloudflared", "share")


def detect_env(env: dict | None = None, platform_name: str | None = None) -> str:
    """Classify the host from environment variables (testable: pass env + platform_name)."""
    env = dict(os.environ) if env is None else dict(env)
    plat = (platform_name or sys.platform).lower()
    if any(k in env for k in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE", "KAGGLE_NOTEBOOK_ID", "KAGGLE_DATA_PROXY_URL")):
        return "kaggle"
    if any(k in env for k in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_TPU_ADDR", "COLAB_JUPYTER_IP")):
        return "colab"
    if env.get("SSH_CONNECTION") or env.get("SSH_CLIENT") or env.get("SSH_TTY"):
        return "remote"
    if plat.startswith("win") or plat == "darwin":
        return "local"
    if env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"):
        return "local"
    return "remote"


def expose_plan(env_kind: str, tunnel_mode: str = "auto") -> str:
    """Pick how the UI is exposed: browser | colab-window | tunnel | share | hint."""
    mode = (tunnel_mode or "auto").strip().lower()
    if mode in ("cloudflared", "tunnel", "on", "yes", "true", "1"):
        return "tunnel"
    if mode == "share":
        return "share"
    if mode == "off":
        if env_kind == "local":
            return "browser"
        if env_kind == "colab":
            return "colab-window"          # still private, still automatic
        return "hint"
    # auto
    return {"local": "browser", "colab": "colab-window", "kaggle": "tunnel", "remote": "hint"}.get(env_kind, "hint")


def runpod_url(port: int, env: dict | None = None) -> str | None:
    env = os.environ if env is None else env
    pod = env.get("RUNPOD_POD_ID")
    return f"https://{pod}-{int(port)}.proxy.runpod.net" if pod else None


def remote_hint(port: int, env: dict | None = None) -> str:
    """What to print when the host is headless and no tunnel was requested."""
    port = int(port)
    lines = [
        f"[ui] headless host detected - the UI is listening on 0.0.0.0:{port} (no browser here).",
        f"[ui] from your own computer run:  ssh -L {port}:127.0.0.1:{port} <user>@<this-host>",
        f"[ui] then open:  http://127.0.0.1:{port}",
    ]
    rp = runpod_url(port, env)
    if rp:
        lines.append(f"[ui] RunPod proxy URL:  {rp}")
    lines.append(f"[ui] Docker: publish the port (-p {port}:{port}) and open http://127.0.0.1:{port} on the host")
    lines.append(f"[ui] or get a public https link automatically:  duborchestra ui --tunnel cloudflared")
    return "\n".join(lines)
