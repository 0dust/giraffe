# Base and uv images are pinned by digest, and dependencies come from uv.lock,
# so a rebuild installs the same versions CI tested.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY --from=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --create-home --uid 10001 giraffe && mkdir -p /work && chown giraffe:giraffe /work
USER giraffe
WORKDIR /work
ENTRYPOINT ["giraffe"]
