import logging
import subprocess
from pathlib import Path

logger = logging.getLogger("ai_notetaker")


def extract_audio(video_path: Path, wav_path: Path) -> None:
    logger.debug("Extracting audio: %s -> %s", video_path, wav_path)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(wav_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    logger.debug("Audio extraction complete: %s", wav_path)
