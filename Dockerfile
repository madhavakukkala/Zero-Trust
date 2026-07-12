# Zero-Trust Fraud Detection — production image (serving only).
# The large training CSVs are NOT needed at runtime; only the prebuilt
# models/ and reports/ artifacts are copied in.
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code + trained artifacts
COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/
COPY reports/ ./reports/
COPY run.py .

EXPOSE 8000

# Respect a platform-provided $PORT (Render / Railway / Cloud Run), default 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
