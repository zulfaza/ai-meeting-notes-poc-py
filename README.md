# AI Meeting Notes POC

CLI tool to automatically generate meeting notes from video recordings. Extracts audio, transcribes speech, identifies speakers, and summarizes key points with action items.

## Code Flow

```
Video File
    ↓
┌─────────────────────────────────────────────────────────────────┐
│ 1. extract_audio()                                               │
│    ffmpeg: video → mono 16kHz WAV                               │
└─────────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. transcribe()                                                  │
│    OpenAI whisper-1: audio → text segments (start, end, text)   │
└─────────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. diarize()                                                     │
│    pyannote/speaker-diarization-3.1: audio → speaker segments   │
│    Uses MPS/CUDA if available, else CPU                         │
│    Caches results to diarization.json                           │
└─────────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. assign_speakers() (merge.py)                                  │
│    Match transcript segments to speakers by time overlap        │
│    Each text segment assigned to speaker with max overlap       │
└─────────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────────┐
│ 5. summarize()                                                   │
│    GPT-5-nano: speaker transcript → summary + action items      │
└─────────────────────────────────────────────────────────────────┘
    ↓
Meeting Notes (summary.md)
```

## Module Overview

| File | Purpose |
|------|---------|
| `extract_audio.py` | FFmpeg wrapper: extracts 16kHz mono WAV from video |
| `transcribe.py` | OpenAI Whisper API client, parses verbose JSON response |
| `diarize.py` | pyannote speaker diarization with MPS/CUDA/CPU auto-detection |
| `merge.py` | Time-based overlap algorithm to assign speakers to transcript |
| `summarize.py` | GPT-5-nano prompt for meeting summary + action items |
| `models.py` | Typed dataclasses: TranscriptSegment, SpeakerSegment, etc. |
| `io.py` | JSON/text file writers |
| `cli.py` | Main orchestrator: 5-step pipeline with progress logging |

## Requirements
- Python 3.11+
- ffmpeg in PATH
- `OPENAI_API_KEY` for OpenAI APIs (transcription + summarization)
- `HF_TOKEN` for Hugging Face (pyannote speaker diarization model)

## Setup
Copy `.env.example` to `.env` and fill in your API keys:
```bash
cp .env.example .env
# Edit .env with your keys
```

Or set environment variables directly:
```bash
export OPENAI_API_KEY=your_key
export HF_TOKEN=hf_your_token
```

Get your HF_TOKEN from https://huggingface.co/settings/tokens (needed to download pyannote models)

## Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Run
```bash
python -m ai_notetaker /path/to/video.mp4
```

Outputs written to `out/<video_stem>/`:
- `audio.wav` - extracted audio
- `transcript.json` - raw whisper segments
- `diarization.json` - cached speaker segments
- `speaker_segments.json` - merged data
- `speaker_transcript.txt` - human-readable transcript
- `summary.md` - meeting summary with action items
