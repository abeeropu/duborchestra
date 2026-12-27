"""Tiny dataclasses used across stages. Every stage serializes to plain dicts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass
class Word:
    start: float
    end: float
    word: str


@dataclass
class AsrSegment:
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class DiarTurn:
    start: float
    end: float
    speaker: str


@dataclass
class Line:
    """One speaker-attributed subtitle line, carried through every stage."""

    id: int
    speaker: str
    start: float
    end: float
    text: str
    translation: str = ""
    audio_path: str = ""
    audio_dur: float = 0.0
    flags: list[str] = field(default_factory=list)


def to_dict(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    if isinstance(obj, list):
        return [to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


def from_dict(cls, data: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})
