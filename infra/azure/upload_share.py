# /// script
# requires-python = ">=3.10"
# dependencies = ["azure-storage-file-share>=12.20"]
# ///
"""Upload a directory and a file into an Azure Files share.

Used by upload_dinov3.sh instead of `az storage file upload-batch`, which needs
the XML parser in az's own Python and fails where that Python is broken.
Run with uv, which installs the one dependency on the fly:

    uv run upload_share.py --account A --share S --key-env KEY \
        --dir ~/Workspace/dinov3:dinov3 --file weights.pth:weights/weights.pth
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from azure.core.exceptions import ResourceExistsError
from azure.storage.fileshare import ShareClient


def ensure_dir(share: ShareClient, path: str, made: set[str]) -> None:
    parts = [p for p in path.split("/") if p]
    for i in range(1, len(parts) + 1):
        sub = "/".join(parts[:i])
        if sub in made:
            continue
        try:
            share.get_directory_client(sub).create_directory()
        except ResourceExistsError:
            pass
        made.add(sub)


def upload(share: ShareClient, src: Path, dest: str, made: set[str]) -> None:
    parent = dest.rsplit("/", 1)[0] if "/" in dest else ""
    if parent:
        ensure_dir(share, parent, made)
    with src.open("rb") as fh:
        share.get_file_client(dest).upload_file(fh, max_concurrency=4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", required=True)
    ap.add_argument("--share", required=True)
    ap.add_argument("--key-env", required=True, help="name of the env var holding the account key")
    ap.add_argument("--dir", action="append", default=[], help="LOCAL_DIR:DEST_DIR, uploaded recursively")
    ap.add_argument("--file", action="append", default=[], help="LOCAL_FILE:DEST_PATH")
    args = ap.parse_args()

    key = os.environ.get(args.key_env)
    if not key:
        raise SystemExit(f"${args.key_env} is empty")
    share = ShareClient(f"https://{args.account}.file.core.windows.net", args.share, credential=key)
    made: set[str] = set()

    for spec in args.dir:
        local, dest = spec.split(":", 1)
        root = Path(local).expanduser()
        files = [p for p in root.rglob("*") if p.is_file()]
        for i, p in enumerate(files, 1):
            upload(share, p, f"{dest}/{p.relative_to(root).as_posix()}", made)
            if i % 100 == 0 or i == len(files):
                print(f"  {dest}: {i}/{len(files)} files", flush=True)

    for spec in args.file:
        local, dest = spec.split(":", 1)
        src = Path(local).expanduser()
        print(f"  {dest}: {src.stat().st_size / 2**20:.0f} MB ...", flush=True)
        upload(share, src, dest, made)
        print(f"  {dest}: done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
