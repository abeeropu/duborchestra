"""DubOrchestra - open, fully local universal dubbing machine.

Pipeline (one stage per module, each stage caches JSON in `workdir`):

    extract -> shots -> asr -> diarize -> segments -> translate -> tts -> align -> render

Any duration: videos longer than `chunk.max_seconds` are split after sentences (at quiet pauses,
5-6 minute pieces) into pieces, each piece runs the full pipeline in its own sub-workdir (resumable),
the same speakers keep the same voice across pieces (SpeakerBank), and the pieces are stitched back
into one final.mp4 + dub.srt.

Every model is open-source and runs locally:
    ASR        faster-whisper large-v3-turbo      (MIT, 99 languages)
    Diarize    pyannote.audio community-1         (MIT code, open weights)
    Translate  Hy-MT3-7B GGUF via llama.cpp       (Apache-2.0, 102 languages)
    TTS/clone  VoxCPM2                            (Apache-2.0, 30 languages + Bengali draft)
    Mix        Demucs + ffmpeg                    (MIT / LGPL)
"""

__version__ = "0.2.0"
