FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY configs/ configs/

# Run unprivileged: the process only reads video and writes its output
# directory, so it never needs root.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data && chown appuser:appuser /data
USER appuser

# Example: docker run --rm -v "$PWD/data:/data" sitevision \
#   --source /data/clip.mp4 --config configs/retail_entry.json --out /data/out
ENTRYPOINT ["python", "-m", "sitevision.cli"]
