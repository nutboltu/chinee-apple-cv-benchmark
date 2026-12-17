#!/usr/bin/env bash
# Copy the DINOv3 code and ViT-B/16 weights into the private, read-only file share
# the app mounts. Run after the first `terraform apply -target=...` (see README).
#   ./upload_dinov3.sh [path/to/dinov3 repo] [path/to/weights.pth]
set -euo pipefail
cd "$(dirname "$0")"

REPO="${1:-$HOME/Workspace/dinov3}"
WEIGHTS="${2:-$HOME/.cache/torch/hub/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth}"
[[ -f "$REPO/hubconf.py" ]] || { echo "no DINOv3 repo at $REPO"; exit 1; }
[[ -f "$WEIGHTS" ]] || { echo "no weights at $WEIGHTS"; exit 1; }

ACCOUNT=$(terraform output -raw storage_account)
SHARE=$(terraform output -raw share_name)
RG=$(terraform output -raw resource_group)
KEY=$(az storage account keys list -g "$RG" -n "$ACCOUNT" --query "[0].value" -o tsv)

# Code only: no .git history, no notebooks
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
rsync -a --exclude .git --exclude '*.ipynb' --exclude notebooks "$REPO/" "$STAGE/dinov3/"

az storage directory create --account-name "$ACCOUNT" --account-key "$KEY" --share-name "$SHARE" --name weights -o none
az storage file upload-batch --account-name "$ACCOUNT" --account-key "$KEY" \
  --destination "$SHARE" --destination-path dinov3 --source "$STAGE/dinov3" -o none
az storage file upload --account-name "$ACCOUNT" --account-key "$KEY" \
  --share-name "$SHARE" --path "weights/$(basename "$WEIGHTS")" --source "$WEIGHTS" -o none
echo "uploaded DINOv3 code and $(basename "$WEIGHTS") to $ACCOUNT/$SHARE"
