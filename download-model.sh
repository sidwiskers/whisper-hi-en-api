#!/bin/sh
set -eu

MODEL="${1:-${WHISPER_MODEL:-base-q5_1}}"
DEST_DIR="${2:-${MODEL_DIR:-/app/models}}"
mkdir -p "$DEST_DIR"

OUT="${DEST_DIR}/ggml-${MODEL}.bin"
if [ -f "$OUT" ] && [ -s "$OUT" ]; then
  echo "Model already present: $OUT ($(wc -c < "$OUT") bytes)"
  exit 0
fi

if [ -n "${WHISPER_MODEL_URL:-}" ]; then
  URL="$WHISPER_MODEL_URL"
else
  URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-${MODEL}.bin"
fi

echo "Downloading model '$MODEL' from $URL -> $OUT"
TMP="${OUT}.tmp"
rm -f "$TMP"
curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -o "$TMP" "$URL"
SIZE="$(wc -c < "$TMP")"
if [ "$SIZE" -lt 1000000 ]; then
  echo "Downloaded file unexpectedly small (${SIZE} bytes); aborting" >&2
  rm -f "$TMP"
  exit 1
fi
mv "$TMP" "$OUT"
echo "Downloaded $OUT ($SIZE bytes)"
