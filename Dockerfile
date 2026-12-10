FROM ghcr.io/prefix-dev/pixi:0.46.0-bookworm

# Ensure sans-serif fonts exist for libass subtitle burn-in inside slim Linux containers
RUN apt-get update && apt-get install -y --no-install-recommends fontconfig fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency specs first so the pixi environment layer stays cached
COPY pyproject.toml pixi.lock README.md LICENSE ./
COPY src ./src

RUN pixi install --locked

ENV CAPTION_OBVIOUS_MODELS=/cache/models \
    HF_HOME=/cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

VOLUME ["/app/outputs", "/app/configs", "/cache"]
EXPOSE 7860

ENTRYPOINT ["pixi", "run", "start"]
