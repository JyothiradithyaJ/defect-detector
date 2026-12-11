# Stage 1: Build static frontend bundle (web/dist)
FROM node:20-slim AS web-builder
WORKDIR /app/web
COPY web/package.json web/package-lock.json* ./
RUN npm install
COPY web/ ./
RUN npm run build

# Stage 2: Python CPU runtime serving API + web/dist on port 7860 (HF Spaces Docker)
FROM python:3.12-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    HF_HOME=/tmp/hf_cache \
    TORCH_HOME=/tmp/torch_cache \
    XDG_CACHE_HOME=/tmp/cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    git libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY server/requirements.txt /app/server/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision && \
    pip install --no-cache-dir -r /app/server/requirements.txt \
    open_clip_torch timm scikit-learn scipy numpy safetensors

COPY v3/ /app/v3/
COPY server/ /app/server/
COPY --from=web-builder /app/web/dist /app/web/dist

RUN mkdir -p /app/server/cache /tmp/hf_cache /tmp/torch_cache /tmp/cache && \
    chmod -R 777 /app/server/cache /tmp/hf_cache /tmp/torch_cache /tmp/cache

EXPOSE 7860
CMD ["python", "-m", "uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
