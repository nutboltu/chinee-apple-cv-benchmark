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

# Upload with the Azure SDK through uv: `az storage file ...` needs the XML parser in
# az's own Python, which is broken in some Homebrew installs.
AZ_SHARE_KEY="$KEY" uv run --quiet --python 3.13 upload_share.py \
  --account "$ACCOUNT" --share "$SHARE" --key-env AZ_SHARE_KEY \
  --dir "$STAGE/dinov3:dinov3" --file "$WEIGHTS:weights/$(basename "$WEIGHTS")"
echo "uploaded DINOv3 code and $(basename "$WEIGHTS") to $ACCOUNT/$SHARE"
