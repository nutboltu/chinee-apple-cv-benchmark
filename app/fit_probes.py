"""Fit the probes the detection API serves: one per season, on every annotated tile.

The paper's head, unchanged: frozen DINOv3 ViT-B/16 tokens at 448 px, the
ternary label rule (cells >= 0.50 covered are weed, <= 0.10 are not, the band
between is dropped), markers punched out, balanced class weights and
LogisticRegression(C=1). The decision threshold is the best-F1 threshold on the
training cells, the same rule the paper uses (A3), so no test data is involved.

Unlike the paper's runs, nothing is held out: a deployed model should learn
from every labelled tile. Its accuracy is the paper's held-out numbers, not
anything this script could print.

Reads only the cached tokens in pipelines/dinov3-linear-probe/.feature_cache,
so it runs in seconds on a CPU and never loads the backbone.

    python app/fit_probes.py            # writes app/models/probe_{wet,dry}.joblib
"""
from __future__ import annotations

import datetime
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROBE = ROOT / "pipelines" / "dinov3-linear-probe"
for p in (str(ROOT), str(PROBE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import ablate_labels as ab  # noqa: E402
import train_probe as tp  # noqa: E402
from metrics import segmentation as pe  # noqa: E402

SEASONS = {
    "wet": dict(dataset="matured-wet-30m", zips="wet_batch_*.zip", crib="tile_markers.csv",
                paper="0.953 patch AP and 0.765 mask IoU, mean of the two held-out sites"),
    "dry": dict(dataset="matured-dry-30m", zips="batch_*.zip", crib="v1/tile_markers.csv",
                paper="0.706 patch AP and 0.423 mask IoU, mean of the two held-out sites"),
}
IMG_SIZE, PATCH, ARCH = 448, 16, "dinov3_vitb16"


def fit(season: str) -> dict:
    cfg = SEASONS[season]
    proc = ROOT / "datasets" / cfg["dataset"] / "processed"
    zips = [str(proc / cfg["zips"])]
    shapes = tp.read_cvat_zips(zips)
    tiles = tp.index_tiles(proc)
    crib = tp.read_marker_boxes(proc / cfg["crib"])
    names = [n for n in sorted(shapes) if n in tiles]
    args = SimpleNamespace(cache=PROBE / ".feature_cache", family="dinov3", arch=None,
                           img_size=IMG_SIZE, dataset=cfg["dataset"], repo=None, weights=None)
    cache = Path(args.cache) / ab.cache_key(args)
    missing = [n for n in names if not ab._cache_path(cache, n).exists()]
    if missing:
        raise SystemExit(f"{season}: {len(missing)} tiles have no cached tokens in {cache}. "
                         "This script never runs the backbone, so cache them first.")
    recs = ab.build_records(names, tiles, shapes, crib, args)

    X, Y, W = ab.train_matrix(recs, range(len(recs)), "full")
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X, Y, sample_weight=ab.balance(Y, W))
    thresh, _ = pe.best_f1_threshold(Y, clf.predict_proba(X)[:, 1])

    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    return {
        "clf": clf, "family": "dinov3", "arch": ARCH, "img_size": IMG_SIZE, "patch": PATCH,
        "l2_normalized": True, "thresh": float(thresh), "season": season,
        "dataset": cfg["dataset"], "tiles": len(recs), "cells": int(len(Y)),
        "positives": int(Y.sum()), "paper_held_out": cfg["paper"],
        "trained": datetime.date.today().isoformat(), "commit": commit,
    }


def main() -> int:
    out = HERE / "models"
    out.mkdir(exist_ok=True)
    card = {}
    for season in SEASONS:
        b = fit(season)
        joblib.dump(b, out / f"probe_{season}.joblib")
        card[season] = {k: v for k, v in b.items() if k != "clf"}
        print(f"{season}: {b['tiles']} tiles, {b['cells']} training cells "
              f"({b['positives']} weed), threshold {b['thresh']:.3f}")
    (out / "models.json").write_text(json.dumps(card, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
