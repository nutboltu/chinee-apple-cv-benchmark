# Chinee apple detection app: React page + detection API in one image.
# Build from the repo root:
#   docker build -f app/Dockerfile -t chinee-detect .                          # CPU
#   docker build -f app/Dockerfile --build-arg TORCH_INDEX=cu126 -t chinee-detect:gpu .
# The GPU build is x86-only (CUDA wheels), so build it in the cloud with
# infra/azure/build_push.sh rather than on an ARM Mac.
#
# The DINOv3 code and weights are NOT in the image (Meta's licence gates the
# weights). Mount them at run time, see app/README.md.

# ---- 1. the React page ------------------------------------------------------
FROM node:22-slim AS frontend
WORKDIR /build
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci --no-fund --no-audit
COPY app/frontend/ ./
RUN npm run build

# ---- 2. the API -------------------------------------------------------------
FROM python:3.12-slim
ARG TORCH_INDEX=cpu

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DINOV3_REPO=/opt/dinov3 \
    DINOV3_WEIGHTS=/opt/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth \
    TORCH_HOME=/tmp/torch XDG_CACHE_HOME=/tmp/cache MPLCONFIGDIR=/tmp/mpl

RUN pip install --index-url https://download.pytorch.org/whl/${TORCH_INDEX} torch torchvision
COPY app/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

RUN useradd --create-home --uid 10001 detect
WORKDIR /srv
COPY backbones/ backbones/
COPY app/__init__.py app/fit_probes.py app/
COPY app/api/ app/api/
COPY app/detector/ app/detector/
COPY app/models/ app/models/
COPY --from=frontend /build/dist/ app/frontend/dist/
RUN chown -R root:root /srv && chmod -R a-w /srv
USER detect

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/v1/health')"
# Listens on 0.0.0.0 inside the container. main.py refuses to start like that
# unless DETECT_API_KEYS is set, or DETECT_AUTH=easyauth with DETECT_ALLOWED_EMAILS.
# The device is picked automatically (cuda, then cpu); set DETECT_DEVICE=cuda to
# make a missing GPU fail at start-up instead of quietly running on CPU.
CMD ["python", "app/api/main.py", "--host", "0.0.0.0", "--port", "8000"]
