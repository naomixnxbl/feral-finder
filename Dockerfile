# Feral Finder web app: MegaDetector (from the speciesnet package) + your ONNX classifier.
FROM python:3.12-slim

# OpenCV, which MegaDetector's yolov5 code imports, needs these system libraries
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

# PyTorch CPU-only build first: the default one ships GPU code and is several times bigger
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir speciesnet
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY app/ app/

# Run as an ordinary user, not root (uid 1000 matches the usual first WSL/Linux user)
RUN useradd --create-home --uid 1000 feral && mkdir -p /data/jobs /cache/kagglehub \
 && chown -R feral /data /cache
USER feral

ENV FERAL_MODEL_DIR=/models \
    FERAL_JOBS_DIR=/data/jobs \
    KAGGLEHUB_CACHE=/cache/kagglehub \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
