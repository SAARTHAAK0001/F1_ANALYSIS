FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install only the runtime dependencies needed by the prediction API.
COPY requirements-docker.txt .
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-docker.txt

# The API needs its source code and the trained model artifacts.
COPY Src/ ./Src/
COPY Models/ ./Models/

EXPOSE 8000

CMD ["sh", "-c", "python -m uvicorn Src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
