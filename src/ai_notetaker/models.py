from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    segments: List[TranscriptSegment]
    language: Optional[str]


@dataclass(frozen=True)
class SpeakerSegment:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class SpeakerTranscriptSegment:
    start: float
    end: float
    speaker: str
    text: str
