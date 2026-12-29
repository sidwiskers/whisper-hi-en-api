# whisper-hi-en-api

Ultra-lightweight **English + Hindi** speech-to-text API built for low-RAM CPU hosting (like Render Free Tier's 512 MB RAM container).

## Architecture
- **Go stdlib HTTP server** (~8–12 MB idle RAM, zero external Go dependencies)
- **`whisper.cpp` (`v1.9.6`) `whisper-cli`** invoked in **one-shot subprocess mode** so 100% of model RAM is reclaimed by the OS immediately after each transcription
- **Single-request mutex queue** so concurrent calls never double memory usage
- **`ffmpeg`** converts any uploaded audio/video format (`mp3`, `wav`, `m4a`, `ogg`, `opus`, `webm`, `mp4`, `flac`) to 16 kHz mono PCM WAV
- Default baked model: **`ggml-base-q5_1.bin` (~57 MB)** — switchable via `WHISPER_MODEL` (`tiny-q5_1`, `base-q5_1`, `small-q5_1`, or custom URL via `WHISPER_MODEL_URL`)

## Endpoints
| Endpoint | Description |
| :--- | :--- |
| `GET /` | Service info & endpoint summary |
| `GET /health` | Status, model readiness, server RSS, last child `peak_rss_mb`, cgroup RAM usage/limit |
| `GET /ui` | Simple browser test UI |
| `POST /transcribe` | `multipart/form-data` (`file`/`audio`), `application/json` (`{"url": "..."}`), or raw audio bytes |
| `POST /v1/audio/transcriptions` | OpenAI-compatible transcription endpoint |
| `POST /v1/audio/translations` | OpenAI-compatible translate-to-English endpoint |

## Examples

```bash
# Multipart file upload (Hindi)
curl -X POST "$URL/transcribe" \
  -F "file=@sample.mp3" \
  -F "language=hi"

# Auto-detect (English / Hindi / Hinglish)
curl -X POST "$URL/transcribe" \
  -F "file=@sample.wav" \
  -F "language=auto"

# JSON URL input
curl -X POST "$URL/transcribe" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://example.com/audio.mp3","language":"en"}'

# Translate Hindi audio -> English text
curl -X POST "$URL/v1/audio/translations" \
  -F "file=@hindi.ogg"
```

## Environment Variables
| Variable | Default | Notes |
| :--- | :--- | :--- |
| `PORT` | `10000` | HTTP port (Render sets this automatically) |
| `WHISPER_MODEL` | `base-q5_1` | `tiny-q5_1` (31 MB), `base-q5_1` (57 MB), `small-q5_1` (181 MB) |
| `WHISPER_MODEL_URL` | *(Hugging Face)* | Optional custom `.bin` model URL |
| `WHISPER_THREADS` | `2` | CPU threads passed to `whisper-cli` |
| `DEFAULT_LANGUAGE` | `auto` | `auto`, `en`, `hi`, etc. |
| `MAX_UPLOAD_MB` | `25` | Max upload / download size |
| `MAX_DURATION_SEC` | `300` | Audio trimmed to this length |
| `REQUEST_TIMEOUT_SEC` | `180` | Per-request timeout |
| `API_KEY` | *(empty)* | Optional bearer / `X-API-Key` auth for transcription endpoints |
