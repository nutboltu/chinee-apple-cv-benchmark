#!/usr/bin/env bash
# Build the GPU image and push it to the registry Terraform made.
#   ./build_push.sh            build in Azure (ACR Tasks), nothing heavy on this Mac
#   ./build_push.sh --local    build here for linux/amd64 and push; needed on a Free Trial,
#                              where ACR Tasks is paused
# TORCH_INDEX picks the torch build: cu126 (default, runs on GPU or CPU, ~6 GB) or cpu
# (CPU only, ~1.8 GB, much quicker to push). On a Free Trial, before GPU quota:
#   TORCH_INDEX=cpu ./build_push.sh --local      with image_tag = "cpu-1" in terraform.tfvars
set -euo pipefail
TORCH_INDEX="${TORCH_INDEX:-cu126}"
cd "$(dirname "$0")"
ROOT=$(cd ../.. && pwd)
ACR=$(terraform output -raw acr_name)
SERVER=$(terraform output -raw acr_login_server)
# The tag comes from terraform.tfvars, not from the last apply's outputs, so a new
# image_tag is pushed before the apply that deploys it.
TAG=$(echo 'var.image_tag' | terraform console | tr -d '"')
IMAGE="$SERVER/chinee-detect:$TAG"

if [[ "${1:-}" == "--local" ]]; then
  az acr login -n "$ACR"
  docker buildx build --platform linux/amd64 --build-arg TORCH_INDEX="$TORCH_INDEX" \
    -f "$ROOT/app/Dockerfile" -t "$IMAGE" --push "$ROOT"
else
  # The build context is the repo root; .dockerignore lets only app/ and backbones/ in.
  az acr build -r "$ACR" -t "chinee-detect:$TAG" --platform linux/amd64 \
    --build-arg TORCH_INDEX="$TORCH_INDEX" -f "$ROOT/app/Dockerfile" "$ROOT"
fi
echo "pushed $IMAGE (torch build: $TORCH_INDEX)"
