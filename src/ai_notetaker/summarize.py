import logging
from typing import Iterable, List

from openai import OpenAI

from .models import SpeakerTranscriptSegment

logger = logging.getLogger("ai_notetaker")


def _get_output_text(response: object) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()
    output = getattr(response, "output", None)
    if isinstance(output, list):
        chunks: List[str] = []
        for item in output:
            content = getattr(item, "content", None)
            if isinstance(content, list):
                for part in content:
                    text = getattr(part, "text", None)
                    if isinstance(text, str):
                        chunks.append(text)
        if chunks:
            return "\n".join(chunks).strip()
    raise ValueError("summary response has no text")


def _format_transcript(segments: Iterable[SpeakerTranscriptSegment]) -> str:
    return "\n".join(f"{seg.speaker}: {seg.text}" for seg in segments)


def summarize(segments: List[SpeakerTranscriptSegment], client: OpenAI) -> str:
    logger.debug("Starting summary generation for %d segments", len(segments))
    transcript = _format_transcript(segments)
    prompt = (
        "Summarize the meeting transcript. Provide: \n"
        "- 3-6 bullet key points\n"
        "- Action items with owners if available\n"
        "- Decisions\n\n"
        "Transcript:\n"
        f"{transcript}"
    )
    response = client.responses.create(
        model="gpt-5-nano",
        input=[{"role": "user", "content": prompt}],
    )
    result = _get_output_text(response)
    logger.debug("Summary generation complete: %d characters", len(result))
    return result
