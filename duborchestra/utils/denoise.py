"""Speech enhancement for voice-reference clips: DeepFilterNet3 (MIT, pip `deepfilternet`).

A clone reference cut from a noisy room / mic rumble teaches the cloner the noise, so the dub
sounds "off". DeepFilterNet3 is a small CPU model that cleans speech in one pass. Optional:
when the package is not installed the reference is left untouched (and nothing is auto-installed
unless `tts.denoise_refs: true`).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def available() -> bool:
    """True when the DeepFilterNet package (`df`) is importable in this interpreter."""
    if sys.modules.get("df") is not None:
        return True
    try:
        return importlib.util.find_spec("df") is not None
    except Exception:  # noqa: BLE001 - a broken install counts as unavailable
        return False


def denoise_wav(src: str | Path, dst: str | Path) -> Path | None:
    """Denoise `src` into `dst` (cached: reused while `dst` is newer than `src`). None on any failure."""
    src, dst = Path(src), Path(dst)
    try:
        if dst.exists() and dst.stat().st_size > 1000 and dst.stat().st_mtime >= src.stat().st_mtime:
            return dst
    except OSError:
        pass
    try:
        import torch  # noqa: F401  (deepfilternet runs on torch)
        from df.enhance import enhance, init_df, load_audio, save_audio

        model, df_state, _ = init_df()
        sr = int(df_state.sr())
        audio, _ = load_audio(str(src), sr=sr)
        out = enhance(model, df_state, audio)
        dst.parent.mkdir(parents=True, exist_ok=True)
        save_audio(str(dst), out, sr)
        if dst.exists() and dst.stat().st_size > 1000:
            return dst
    except Exception:  # noqa: BLE001 - enhancement is an improvement, never a requirement
        return None
    return None
