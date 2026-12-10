# Lightweight CPU-only Cloud Run Job image for RollMetrics Phase 2 harvesting
# (HUD OCR + bout segmentation + scoreboard v2 blackout masking + H.264 encode + GCS upload).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# System packages: ffmpeg, OpenCV runtime libs, and gcloud storage CLI.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    gnupg \
    libgl1 \
    libglib2.0-0 \
    && echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" \
       > /etc/apt/sources.list.d/google-cloud-sdk.list \
    && curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg \
       | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg \
    && apt-get update && apt-get install -y --no-install-recommends google-cloud-cli \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install backend package + headless OpenCV + python-dotenv + RapidOCR ONNXRuntime (PP-OCRv4).
COPY pyproject.toml README.md /app/
COPY backend/rollmetrics /app/backend/rollmetrics
RUN pip install --upgrade pip \
    && pip install /app \
       "opencv-python-headless>=4.10.0" \
       "python-dotenv>=1.0.1" \
       "rapidocr-onnxruntime==1.4.4"

# Pre-warm and verify RapidOCR PP-OCRv4 ONNX weights inside the image layer for instant cold start.
RUN python -c "import cv2, numpy as np; from rapidocr_onnxruntime import RapidOCR; ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1); img = np.full((96, 320, 3), 255, dtype=np.uint8); cv2.putText(img, '5:00  2  0', (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3); res, _ = ocr(img); assert res, 'RapidOCR returned empty result on smoke image'; print('RapidOCR baked OK:', [r[1] for r in res])"

# Copy harvester scripts and HUD template config (never bundles data/runtime or heldout splits).
COPY scripts/harvest_train_v1.py scripts/factory_segment_and_label.py /app/scripts/
COPY knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json \
     /app/knowledge_base/evals/scoreboard_v2/factory_staging/hud_templates.json

ENTRYPOINT ["python", "/app/scripts/harvest_train_v1.py"]
CMD ["--smoke-test"]
