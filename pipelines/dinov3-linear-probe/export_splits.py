"""Write the probe's splits to disk so another pipeline can train on the same ones.

Review action A2 asks for a paired probe against detector comparison. Today each
pipeline draws its own split, so the wet comparison put 13 frames and 149 plants
on one side and 12 frames and 113 plants on the other and called the result a
comparison. Nothing about the models can be read off that.

The site-held-out splits are already shared by construction, because both
pipelines group by the same frame_blocks.csv and hold out the same block. The
by-photograph splits are not, because each draws its own GroupShuffleSplit. This
writes every split out as explicit frame lists, so the detector can be handed the
probe's own and the rows become paired.

Output, one json per dataset:

    {"by photograph, seed 0": {"train": [frame, ...], "test": [...]}, ...}

Needs no backbone and no features, only the annotation zips and the block csv,
so it runs anywhere in a second.

Usage:
    P=../../datasets/matured-wet-30m/processed
    python export_splits.py --zips "$P/wet_batch_*.zip" --tiles $P \\
        --blocks $P/frame_blocks.csv --dataset matured-wet-30m --out ../../splits
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

import train_probe as tp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--tiles", type=Path, required=True)
    ap.add_argument("--blocks", type=Path, default=None)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--out", type=Path, default=Path("splits"))
    args = ap.parse_args()

    from sklearn.model_selection import GroupShuffleSplit

    shapes = tp.read_cvat_zips(args.zips)
    tiles = tp.index_tiles(args.tiles)
    blocks = tp.read_blocks(args.blocks)
    names = [n for n in sorted(shapes) if n in tiles]
    frames = np.array(sorted({tp.source_of(n) for n in names}))
    print(f"{args.dataset}: {len(names)} annotated tiles over {len(frames)} frames")

    # Same construction as ablate_labels.splits_for, but over frames rather than
    # tiles, because a frame list is what the other pipeline can consume.
    tiles_per_frame = {f: [n for n in names if tp.source_of(n) == f] for f in frames}
    out: dict[str, dict] = {}

    for seed in args.seeds:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=args.test_size,
                                        random_state=seed)
                      .split(np.zeros(len(frames)), groups=frames))
        key = f"by photograph, seed {seed}"
        out[key] = {"train": sorted(frames[tr]), "test": sorted(frames[te])}

    for b in sorted({blocks.get(f, f) for f in frames}) if blocks else []:
        te = [f for f in frames if blocks.get(f, f) == b]
        tr = [f for f in frames if blocks.get(f, f) != b]
        if tr and te:
            out[f"site held out, {b}"] = {"train": sorted(tr), "test": sorted(te)}

    for k, v in out.items():
        n_tr = sum(len(tiles_per_frame[f]) for f in v["train"])
        n_te = sum(len(tiles_per_frame[f]) for f in v["test"])
        v["tiles"] = {"train": n_tr, "test": n_te}
        print(f"  {k:<28} train {len(v['train']):>3} frames / {n_tr:>3} tiles"
              f"   test {len(v['test']):>3} frames / {n_te:>3} tiles")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.dataset}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path}")
    print("hand a test list to the detector with cvat_to_yolo.py --val-groups "
          "$(python -c \"...\"), see pipelines/yolo11-seg/README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
