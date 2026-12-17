#!/usr/bin/env bash
# Build the GPU image and push it to the registry Terraform made.
#   ./build_push.sh            build in Azure (ACR Tasks), nothing heavy on this Mac
#   ./build_push.sh --local    build here for linux/amd64 and push (slower, ~6 GB upload);
#                              use it if ACR Tasks is unavailable on your subscription
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(cd ../.. && pwd)
ACR=$(terraform output -raw acr_name)
IMAGE=$(terraform output -raw image)
TAG=${IMAGE##*:}

if [[ "${1:-}" == "--local" ]]; then
  az acr login -n "$ACR"
  docker buildx build --platform linux/amd64 --build-arg TORCH_INDEX=cu126 \
    -f "$ROOT/app/Dockerfile" -t "$IMAGE" --push "$ROOT"
else
  # The build context is the repo root; .dockerignore lets only app/ and backbones/ in.
  az acr build -r "$ACR" -t "chinee-detect:$TAG" --platform linux/amd64 \
    --build-arg TORCH_INDEX=cu126 -f "$ROOT/app/Dockerfile" "$ROOT"
fi
echo "pushed $IMAGE"
