"""Hugging Face token handling for the optional second diarizer (pyannote/speaker-diarization-community-1).

The token is optional: the default diarizer (NVIDIA Nemotron 3, token-free ONNX) needs none. With a token
the diarize stage also gets pyannote community-1 as its fallback (strongest above 8 speakers) and the
SpeakerBank uses pyannote/embedding instead of the token-free TitaNet embedding.
Where a token is looked up (first hit wins):
  1. HF_TOKEN / HUGGING_FACE_HUB_TOKEN env vars (on Kaggle / Colab the bootstrap loads the `HF_TOKEN` secret into HF_TOKEN)
  2. <DUBORCHESTRA_HOME | ~/.duborchestra>/hf_token  - written by `duborchestra token hf_...` or the web UI field
The token is never written into job configs or logs; only a masked form (hf_a…wxyz) is ever shown.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

MODEL_ID = "pyannote/speaker-diarization-community-1"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
TOKENS_URL = "https://huggingface.co/settings/tokens"
_API = "https://huggingface.co/api"
_ENV_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def home_dir() -> Path:
    return Path(os.environ.get("DUBORCHESTRA_HOME") or (Path.home() / ".duborchestra"))


def token_path() -> Path:
    return home_dir() / "hf_token"


def mask(token: str | None) -> str:
    t = str(token or "")
    return f"{t[:4]}…{t[-4:]}" if len(t) > 10 else ("••••" if t else "")


def valid_format(token: str | None) -> bool:
    t = str(token or "").strip()
    return t.startswith("hf_") and len(t) >= 20 and not any(c.isspace() for c in t)


def load_token() -> str | None:
    """The active token: env vars first, then the saved token file."""
    for k in _ENV_KEYS:
        v = (os.environ.get(k) or "").strip()
        if v:
            return v
    p = token_path()
    try:
        if p.exists():
            v = p.read_text(encoding="utf-8").strip()
            if v:
                return v
    except OSError:
        pass
    return None


def source() -> str | None:
    """Where the active token comes from: 'env HF_TOKEN' | path string | None."""
    for k in _ENV_KEYS:
        if (os.environ.get(k) or "").strip():
            return f"env {k}"
    p = token_path()
    try:
        if p.exists() and p.read_text(encoding="utf-8").strip():
            return str(p)
    except OSError:
        pass
    return None


def save_token(token: str) -> Path:
    """Validate the format, write <home>/hf_token (0600) and activate it in this process (HF_TOKEN)."""
    tok = str(token or "").strip()
    if not valid_format(tok):
        raise ValueError("that does not look like a Hugging Face token (they start with hf_ ...)")
    p = token_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = (tok + "\n").encode("utf-8")
    if os.name == "posix":
        # create the file with 0600 from the start: never a moment where the token is world-readable
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
    else:
        p.write_bytes(data)
    try:
        os.chmod(p, 0o600)                 # also tightens an existing file that had wider permissions
    except OSError:
        pass
    os.environ["HF_TOKEN"] = tok
    return p


def clear_token() -> bool:
    """Remove the saved token file and any HF token from this process env. True if a file was removed."""
    removed = False
    p = token_path()
    try:
        if p.exists():
            p.unlink()
            removed = True
    except OSError:
        pass
    for k in _ENV_KEYS:
        os.environ.pop(k, None)
    return removed


def _get(url: str, token: str, timeout: float = 20.0) -> tuple[int, dict]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "User-Agent": "duborchestra"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace") or "{}"
            try:
                body = json.loads(raw)
            except ValueError:
                body = {}
            return int(getattr(r, "status", 200)), body
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8", "replace") or "{}")
        except Exception:  # noqa: BLE001
            body = {}
        return int(exc.code), body if isinstance(body, dict) else {}
    except Exception as exc:  # noqa: BLE001 - offline / DNS / timeout
        return 0, {"error": str(exc)}


def check_token(token: str | None) -> dict:
    """Ask the Hugging Face API whether `token` is valid and can download the gated diarizer model.

    Returns {ok, user, model_ok, unverified, message}. `ok` = token accepted by whoami-v2.
    `unverified` = Hugging Face could not be reached (token format is fine, saved anyway).
    """
    tok = str(token or "").strip()
    out: dict = {"ok": False, "user": None, "model_ok": False, "unverified": False, "message": ""}
    if not valid_format(tok):
        out["message"] = "That does not look like a Hugging Face token (they start with hf_)."
        return out
    code, body = _get(f"{_API}/whoami-v2", tok)
    if code == 200:
        out["ok"] = True
        out["user"] = body.get("name") or body.get("fullname") or "?"
    elif code in (401, 403):
        out["message"] = f"Hugging Face rejected this token (invalid or revoked). Create a Read token at {TOKENS_URL}"
        return out
    else:
        out["unverified"] = True
        out["message"] = (f"could not reach Hugging Face to verify the token ({body.get('error') or code}) - "
                          f"saved anyway; it will be used on the next job")
        return out
    mcode, _mbody = _get(f"{_API}/models/{MODEL_ID}", tok)
    if mcode == 200:
        out["model_ok"] = True
        out["message"] = f"Token valid (user {out['user']}) - pyannote community-1 ({MODEL_ID}) is unlocked as the second diarizer."
    elif mcode in (401, 403, 404):
        out["message"] = (f"Token valid (user {out['user']}), but this account has not accepted the model terms yet. "
                          f"Open {MODEL_URL} and click Agree, then save the token again.")
    else:
        out["message"] = f"Token valid (user {out['user']}), but the model check returned {mcode}."
    return out


def status(cfg=None) -> dict:
    """Current token state without any network call: {has_token, masked, source}."""
    cfg_tok = None
    if cfg is not None:
        try:
            cfg_tok = (cfg.get("diarize.hf_token") or "").strip() or None
        except Exception:  # noqa: BLE001
            cfg_tok = None
    tok = cfg_tok or load_token()
    src = source() or ("config diarize.hf_token" if cfg_tok else None)
    return {"has_token": bool(tok), "masked": mask(tok) if tok else "", "source": src}
