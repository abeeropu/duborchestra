"""DubOrchestra - open, fully local dubbing orchestrator.

Pipeline (one stage per module, each stage caches JSON in `workdir`):

    extract -> asr -> diarize -> segments -> translate -> tts -> align -> render -> (lipsync)

Every model is open-source and runs locally:
    ASR        faster-whisper large-v3-turbo      (MIT, 99 languages)
    Diarize    pyannote.audio community-1         (MIT code, open weights)
    Translate  Hy-MT3-7B GGUF via llama.cpp       (Apache-2.0, 102 languages)
    TTS/clone  VoxCPM2                            (Apache-2.0, 30 languages)
    Mix        Demucs + ffmpeg                    (MIT / LGPL)
"""

__version__ = "0.1.0"
