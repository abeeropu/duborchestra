"""DubOrchestra - open, fully local universal dubbing machine.

Pipeline (one stage per module, each stage caches JSON in `workdir`):

    extract -> shots -> asr -> diarize -> segments -> translate -> tts -> align -> render

Any duration: videos longer than `chunk.max_seconds` are split after sentences (at quiet pauses,
5-6 minute pieces) into pieces, each piece runs the full pipeline in its own sub-workdir (resumable),
the same speakers keep the same voice across pieces (SpeakerBank), and the pieces are stitched back
into one final.mp4 + dub.srt.

Every model is open-source and runs locally:
    ASR        faster-whisper large-v3-turbo      (MIT, 99 languages)
    Diarize    NVIDIA Nemotron 3 Diarization      (OpenMDW-1.1, ONNX, token-free; optional fallback pyannote community-1 with a free HF token)
    Translate  Hy-MT3-7B GGUF via llama.cpp       (Apache-2.0, 102 languages)
    TTS/clone  VoxCPM2                            (Apache-2.0, 30 languages + Bengali/Urdu draft voices)
    Mix        vocal separation + ffmpeg          (open-source, see render.py)
"""

__version__ = "0.2.0"


def python_cmd(*args: str) -> list[str]:
    """Command that runs `python -m duborchestra ...` in a child process without the current working
    directory shadowing the package: a folder named `duborchestra` in cwd (for example a clone of the
    repo root) would otherwise be imported as an empty namespace package instead of the installed one.

    `-P` (Python 3.11+) keeps cwd off sys.path; `-I` does the same on 3.10 and also ignores PYTHON* env vars.
    """
    import sys

    flag = ["-P"] if sys.version_info >= (3, 11) else ["-I"]
    return [sys.executable, *flag, "-m", "duborchestra", *args]
