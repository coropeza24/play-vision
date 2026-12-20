# Play Vision - container for Hugging Face Spaces (Docker SDK) or any Docker host.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs Spaces as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    PV_HOSTED=1 PV_MAX_CLIP_MINUTES=10 \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=300 STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false YOLO_CONFIG_DIR=/home/user/.config/Ultralytics
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
# CPU-only PyTorch first (much smaller image), then everything else
RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
# bake the default YOLO weights into the image so the first visitor doesn't wait for a download
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')" || true

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
