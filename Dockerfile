# cesium, ready to serve:
#
#   docker run --gpus all -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface -e HF_TOKEN \
#       ghcr.io/justkyriecai/cesium serve nvidia/personaplex-7b-v1
#
# What follows the image's name is the `cesium` command line.  Built for linux/amd64, where a GPU server is: sphn,
# which moshi reads audio with, ships no wheel for arm64 (`docker build --platform linux/amd64 .` on a Mac).

FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends curl build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH=/root/.cargo/bin:$PATH
WORKDIR /src
COPY pyproject.toml Cargo.toml Cargo.lock rust-toolchain.toml README.md LICENSE ./
COPY core core
COPY python python
RUN pip install --no-cache-dir "maturin>=1.7,<2" && maturin build --release --out /wheels

FROM python:3.12-slim
# The fast kernels are compiled on the machine they run on, the first time a server starts: a C compiler.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /wheels /wheels
# Every extra: the image serves whatever the catalog has, and takes a call over either wire.  moshi (the duplex
# extra) pins a huggingface_hub older than diffusers (the h3 extra) takes, and runs with the newer one: it goes
# in without its pins, as CI has it, and what else that extra brings (aiortc, multipart) comes with minicpm-o's.
RUN pip install --no-cache-dir "cesium-engine[tts,omni,dit,h3,minicpm-o] @ file://$(ls /wheels/*.whl)" \
    && pip install --no-cache-dir --no-deps "moshi==0.2.13" \
    && pip install --no-cache-dir sentencepiece einops sphn \
    && rm -rf /wheels
EXPOSE 8000
ENTRYPOINT ["cesium"]
CMD ["--help"]
