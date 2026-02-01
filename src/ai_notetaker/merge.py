import logging
from typing import List

from .models import SpeakerSegment, SpeakerTranscriptSegment, TranscriptSegment

logger = logging.getLogger("ai_notetaker")


def _overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    left = max(start_a, start_b)
    right = min(end_a, end_b)
    return max(0.0, right - left)


def assign_speakers(
    transcript_segments: List[TranscriptSegment],
    speaker_segments: List[SpeakerSegment],
) -> List[SpeakerTranscriptSegment]:
    assigned: List[SpeakerTranscriptSegment] = []
    for segment in transcript_segments:
        best_speaker = "Unknown"
        best_overlap = 0.0
        for speaker_segment in speaker_segments:
            overlap = _overlap(
                segment.start,
                segment.end,
                speaker_segment.start,
                speaker_segment.end,
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker_segment.speaker
        assigned.append(
            SpeakerTranscriptSegment(
                start=segment.start,
                end=segment.end,
                speaker=best_speaker,
                text=segment.text,
            )
        )
    return assigned


def speaker_transcript_text(segments: List[SpeakerTranscriptSegment]) -> str:
    lines = [f"{segment.speaker}: {segment.text}" for segment in segments]
    return "\n".join(lines)
