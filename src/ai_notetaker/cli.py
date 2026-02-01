import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from .diarize import diarize
from .extract_audio import extract_audio
from .io import write_json, write_text
from .logger import setup_logging
from .merge import assign_speakers
from .models import SpeakerTranscriptSegment
from .summarize import summarize
from .transcribe import transcribe

logger = logging.getLogger("ai_notetaker")

TOTAL_STEPS = 5


def _log_step(step_num: int, message: str) -> None:
    logger.info("[Step %d/%d] %s", step_num, TOTAL_STEPS, message)


def _parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI meeting notes POC")
    parser.add_argument("video", help="Path to meeting video file")
    parser.add_argument("--out", default="out", help="Output directory")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    setup_logging()
    load_dotenv()
    args = _parse_args(argv)

    video_path = Path(args.video).expanduser()
    if not video_path.exists():
        logger.error("video path not found: %s", video_path)
        return 1
    if shutil.which("ffmpeg") is None:
        logger.error("ffmpeg not found in PATH")
        return 1
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        logger.error("OPENAI_API_KEY missing")
        return 1

    out_root = Path(args.out).expanduser()
    out_dir = out_root / video_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_path = out_dir / "audio.wav"

    try:
        start_time = time.time()
        logger.info("Starting processing for %s", video_path)

        _log_step(1, "Extracting audio from video...")
        step_start = time.time()
        extract_audio(video_path, audio_path)
        logger.info("  -> Audio extracted in %.1fs", time.time() - step_start)

        client = OpenAI(api_key=openai_key)

        _log_step(2, "Transcribing audio with whisper-1...")
        step_start = time.time()
        transcript = transcribe(audio_path, client)
        write_json(out_dir / "transcript.json", transcript.segments)
        logger.info(
            "  -> Transcription complete: %d segments in %.1fs",
            len(transcript.segments),
            time.time() - step_start,
        )

        _log_step(3, "Diarizing audio with pyannote...")
        step_start = time.time()
        speaker_segments = diarize(audio_path, cache_path=out_dir / "diarization.json")
        unique_speakers = set(seg.speaker for seg in speaker_segments)
        logger.info(
            "  -> Diarization complete: %d speaker segments, %d unique speakers in %.1fs",
            len(speaker_segments),
            len(unique_speakers),
            time.time() - step_start,
        )

        _log_step(4, "Merging transcription and diarization...")
        step_start = time.time()
        merged_segments: list[SpeakerTranscriptSegment] = assign_speakers(
            transcript.segments, speaker_segments
        )
        write_json(out_dir / "speaker_segments.json", merged_segments)
        write_text(
            out_dir / "speaker_transcript.txt",
            _speaker_transcript_text(merged_segments),
        )
        logger.info(
            "  -> Merged %d transcript segments in %.1fs",
            len(merged_segments),
            time.time() - step_start,
        )

        _log_step(5, "Generating summary...")
        step_start = time.time()
        summary = summarize(merged_segments, client)
        write_text(out_dir / "summary.md", summary)
        logger.info("  -> Summary generated in %.1fs", time.time() - step_start)

        total_time = time.time() - start_time
        logger.info("")
        logger.info("Processing complete! (%.1fs total)", total_time)
        logger.info("Output directory: %s", out_dir)
        logger.info("  - transcript.json: Raw transcription segments")
        logger.info("  - diarization.json: Speaker diarization segments (cached)")
        logger.info("  - speaker_segments.json: Merged transcript with speaker labels")
        logger.info("  - speaker_transcript.txt: Human-readable transcript")
        logger.info("  - summary.md: Meeting summary")
    except Exception as exc:
        logger.exception("Error during processing: %s", exc)
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


def _speaker_transcript_text(segments: list[SpeakerTranscriptSegment]) -> str:
    lines = [f"{segment.speaker}: {segment.text}" for segment in segments]
    return "\n".join(lines)
