import logging
from pathlib import Path
from typing import Iterable, List

from openai import OpenAI

from .models import Transcript, TranscriptSegment

logger = logging.getLogger("ai_notetaker")


def _segment_from_raw(raw: object) -> TranscriptSegment:
    if isinstance(raw, dict):
        start = raw.get("start")
        end = raw.get("end")
        text = raw.get("text")
    else:
        start = getattr(raw, "start", None)
        end = getattr(raw, "end", None)
        text = getattr(raw, "text", None)
    if not isinstance(start, (int, float)):
        raise ValueError("transcript segment missing start")
    if not isinstance(end, (int, float)):
        raise ValueError("transcript segment missing end")
    if not isinstance(text, str):
        raise ValueError("transcript segment missing text")
    return TranscriptSegment(start=float(start), end=float(end), text=text.strip())


def _segments_from_raw(raw_segments: object) -> List[TranscriptSegment]:
    if not isinstance(raw_segments, Iterable):
        raise ValueError("transcript segments not iterable")
    segments = [_segment_from_raw(item) for item in raw_segments]
    return segments


def transcribe(audio_path: Path, client: OpenAI) -> Transcript:
    logger.debug("Starting transcription: %s", audio_path)
    with audio_path.open("rb") as audio_file:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="verbose_json",
        )
    raw_segments = getattr(response, "segments", None)
    segments = _segments_from_raw(raw_segments)
    language = getattr(response, "language", None)
    if language is not None and not isinstance(language, str):
        raise ValueError("transcript language invalid")
    logger.debug(
        "Transcription complete: %d segments, language=%s", len(segments), language
    )
    return Transcript(segments=segments, language=language)
