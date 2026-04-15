# ====================================================================
# DeepfakeGuard — Production Dockerfile
# Base: python:3.12-slim-bookworm + uv (fast, deterministic installs)
# ====================================================================

FROM python:3.12-slim-bookworm
COPY --from=docker.io/astral/uv:latest /uv /uvx /bin/

# System dependencies required by OpenCV, dlib, and mediapipe
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    cmake \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency manifests first (Docker layer caching)
COPY pyproject.toml uv.lock ./

# Install all Python dependencies via uv (uses lockfile for reproducibility)
RUN uv sync --frozen --no-dev

# Copy full application source
COPY . .

# Ensure runtime data directories exist
RUN mkdir -p data/encodings data/reference_faces data/logs \
    data/gradcam_outputs data/training_results data/temp

# Download ML models at build time so the container is ready to run
RUN uv run python scripts/download_models.py

# Default server port
ENV PORT=5000
EXPOSE 5000

# Start with gunicorn + eventlet (single worker for SocketIO compatibility)
CMD ["uv", "run", "gunicorn", "--worker-class", "eventlet", \
     "-w", "1", "--bind", "0.0.0.0:5000", "run:app"]
