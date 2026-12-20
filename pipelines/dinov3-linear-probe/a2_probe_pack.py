"""Write the probe's side of the A2 paired comparison to one small file.

The A2 notebook rescores every YOLO11 run on the probe's own cells and bootstraps
probe minus YOLO on the same frames. That needs, per season and split, the probe's
evaluation labels and its test predictions. Both come from cached DINOv3 tokens,
which Colab does not have, so this script writes them once to
splits/a2_probe_pack.npz (a few MB) and the notebook reads that instead of
running a backbone.

Per season it stores every annotated tile's name, source frame, coverage map
(markers punched out, the frozen A1 labels) and ground-truth instances. Per split
it stores the probe's test probabilities and its training-fitted threshold, from
the published head (ternary rule, balanced weights, LogisticRegression(C=1)).

    python a2_probe_pack.py            # needs .feature_cache, a few seconds per split
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ablate_labels as ab  # noqa: E402
import train_probe as tp  # noqa: E402
from metrics import segmentation as pe  # noqa: E402

SEASONS = {
    "matured-dry-30m": dict(zips="batch_*.zip", crib="v1/tile_markers.csv"),
    "matured-wet-30m": dict(zips="wet_batch_*.zip", crib="tile_markers.csv"),
}


def records(dataset):
    cfg = SEASONS[dataset]
    proc = ROOT / "datasets" / dataset / "processed"
    zips = [str(proc / cfg["zips"])]
    shapes = tp.read_cvat_zips(zips)
    tiles = tp.index_tiles(proc)
    crib = tp.read_marker_boxes(proc / cfg["crib"])
    names = [n for n in sorted(shapes) if n in tiles]
    args = SimpleNamespace(cache=HERE / ".feature_cache", family="dinov3", arch=None,
                           img_size=448, dataset=dataset, repo=None, weights=None)
    return ab.build_records(names, tiles, shapes, crib, args)


def fit(recs, tr):
    from sklearn.linear_model import LogisticRegression
    X, Y, W = ab.train_matrix(recs, tr, "full")
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X, Y, sample_weight=ab.balance(Y, W))
    thr, _ = pe.best_f1_threshold(Y, clf.predict_proba(X)[:, 1])
    return clf, float(thr)


def main():
    out, meta = {}, {}
    for ds in SEASONS:
        recs = records(ds)
        src = np.array([r["src"] for r in recs])
        out[f"{ds}|names"] = np.array([r["name"] for r in recs])
        out[f"{ds}|src"] = src
        out[f"{ds}|cov"] = np.stack([r["cov"] for r in recs]).astype(np.float32)
        it, im = [], []
        for i, r in enumerate(recs):
            for m in r["inst"]:
                it.append(i); im.append(np.asarray(m, bool))
        out[f"{ds}|inst_tile"] = np.array(it, int)
        out[f"{ds}|inst_mask"] = np.stack(im)
        splits = json.loads((ROOT / "splits" / f"{ds}.json").read_text())
        meta[ds] = {}
        for key, v in splits.items():
            tr = np.where(np.isin(src, v["train"]))[0]
            te = np.where(np.isin(src, v["test"]))[0]
            clf, thr = fit(recs, tr)
            prob = np.stack([clf.predict_proba(recs[j]["feat"])[:, 1] for j in te])
            out[f"{ds}|{key}|test"] = te
            out[f"{ds}|{key}|train"] = tr
            out[f"{ds}|{key}|prob"] = prob.astype(np.float32)
            meta[ds][key] = {"threshold": thr, "train_tiles": int(len(tr)),
                             "test_tiles": int(len(te))}
            print(f"{ds:16s} {key:26s} train {len(tr):3d} test {len(te):3d} thr {thr:.3f}",
                  flush=True)
    out["meta"] = np.array(json.dumps(meta))
    path = ROOT / "splits" / "a2_probe_pack.npz"
    np.savez_compressed(path, **out)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
