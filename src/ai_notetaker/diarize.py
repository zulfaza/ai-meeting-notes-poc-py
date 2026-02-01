import json
import logging
import time
from pathlib import Path
from typing import List

import torch
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook

from .models import SpeakerSegment

logger = logging.getLogger("ai_notetaker")

_pipeline: Pipeline | None = None


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def _load_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        device = _get_device()
        logger.debug("Loading pyannote/speaker-diarization-3.1 on %s", device)
        _pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
        _pipeline.to(device)
    return _pipeline


def diarize(audio_path: Path, cache_path: Path | None = None) -> List[SpeakerSegment]:
    """Perform speaker diarization using pyannote/speaker-diarization-3.1.

    Args:
        audio_path: Path to audio file
        cache_path: Optional path to cache diarization results as JSON

    Returns:
        List of SpeakerSegment with speaker labels
    """
    logger.debug("Starting diarization: %s", audio_path)
    diarize_start = time.time()

    # Check cache first
    if cache_path and cache_path.exists():
        logger.debug("Loading cached diarization from %s", cache_path)
        with cache_path.open("r") as f:
            data = json.load(f)
        segments = [
            SpeakerSegment(
                start=seg["start"],
                end=seg["end"],
                speaker=seg["speaker"],
            )
            for seg in data.get("segments", [])
        ]
        logger.info("Diarization loaded from cache: %d segments", len(segments))
        return segments

    pipeline = _load_pipeline()

    with ProgressHook() as hook:
        diarization = pipeline(str(audio_path), hook=hook)

    annotation = diarization.speaker_diarization
    segments: List[SpeakerSegment] = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        segments.append(
            SpeakerSegment(
                start=round(turn.start, 3),
                end=round(turn.end, 3),
                speaker=speaker,
            )
        )

    segments.sort(key=lambda seg: seg.start)

    logger.info("Diarization completed in %.1fs", time.time() - diarize_start)
    logger.debug("Found %d speaker segments", len(segments))

    # Save to cache if path provided
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_data = {
            "file": str(audio_path),
            "segments": [
                {"start": seg.start, "end": seg.end, "speaker": seg.speaker}
                for seg in segments
            ],
        }
        with cache_path.open("w") as f:
            json.dump(cache_data, f, indent=2)
        logger.debug("Cached diarization to %s", cache_path)

    return segments
