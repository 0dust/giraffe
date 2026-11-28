FROM python:3.12

RUN apt-get update \
    && apt-get install -y --no-install-recommends git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Claude Code
RUN curl -fsSL https://claude.ai/install.sh | bash

# Official uv image — pinned tool, no install script from the network
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PATH="/root/.local/bin:/workspaces/giraffe/.venv/bin:$PATH"
WORKDIR /workspaces/giraffe
