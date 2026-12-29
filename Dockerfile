# Stage 1: Build whisper.cpp CLI (portable CPU flags, static binary)
FROM debian:bookworm-slim AS whisper-builder

ARG WHISPER_TAG=v1.9.6

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --branch "${WHISPER_TAG}" https://github.com/ggml-org/whisper.cpp.git

WORKDIR /src/whisper.cpp
RUN cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DWHISPER_BUILD_TESTS=OFF \
    -DWHISPER_BUILD_SERVER=OFF \
    -DWHISPER_BUILD_EXAMPLES=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=ON \
    && cmake --build build --target whisper-cli -j"$(nproc)" \
    && strip build/bin/whisper-cli

# Stage 2: Build ultra-lean static Go HTTP wrapper
FROM golang:1.23-alpine AS go-builder

WORKDIR /src
COPY go.mod main.go ./
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/server main.go

# Stage 3: Minimal runtime image
FROM debian:bookworm-slim

ARG DEFAULT_MODEL=base-q5_1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=whisper-builder /src/whisper.cpp/build/bin/whisper-cli /usr/local/bin/whisper-cli
COPY --from=go-builder /out/server /usr/local/bin/server
COPY download-model.sh /usr/local/bin/download-model.sh
RUN chmod +x /usr/local/bin/download-model.sh /usr/local/bin/whisper-cli /usr/local/bin/server

# Bake the compact default model so cold starts don't hit Hugging Face every boot
RUN /usr/local/bin/download-model.sh "${DEFAULT_MODEL}" /app/models

ENV PORT=10000 \
    WHISPER_MODEL=base-q5_1 \
    MODEL_DIR=/app/models \
    WHISPER_THREADS=2 \
    DEFAULT_LANGUAGE=auto \
    MAX_UPLOAD_MB=25 \
    MAX_DURATION_SEC=300 \
    REQUEST_TIMEOUT_SEC=180

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1

CMD ["/usr/local/bin/server"]
