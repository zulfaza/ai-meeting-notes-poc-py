# AI Meeting Notes POC

Minimal CLI to extract audio from a video, transcribe and diarize with OpenAI GPT-4o Transcribe Diarize, and summarize with GPT-5 mini.

## Requirements
- Python 3.11+
- ffmpeg in PATH
- `OPENAI_API_KEY` for OpenAI APIs

## Setup
Copy `.env.example` to `.env` and fill in your API key:
```bash
cp .env.example .env
# Edit .env with your key
```

Or set environment variable directly:
```bash
export OPENAI_API_KEY=your_key
```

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

Outputs written to `out/<video_stem>/`.
