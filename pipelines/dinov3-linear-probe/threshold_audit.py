"""How much did the test-set threshold inflate the published probe numbers?

Patch AP and ROC AUC integrate over every threshold, so they are safe. Precision,
recall, F1, mask IoU, Dice and every instance score are read off one decision
threshold, and in the published runs that threshold was the best-F1 point of the
test split itself (metrics/segmentation.py chose it from whatever scores it was
handed, and every caller handed it the test scores). A number tuned on the
answers is not a held-out number.

This scores one model two ways on each split and prints the difference.

    honest      threshold from the model's own training scores
    published   threshold from the test scores, the best F1 that split allows

Only the threshold differs. The model, the split, the evaluation labels and the
post-processing are identical, so the gap is the inflation and nothing else.
Tokens come from the cache that ablate_labels.py fills, so this costs no
backbone passes once that has run.

Usage:
    P=../../datasets/matured-wet-30m/processed
    python threshold_audit.py --zips "$P/wet_batch_*.zip" --tiles $P \\
        --crib $P/tile_markers.csv --blocks $P/frame_blocks.csv \\
        --dataset matured-wet-30m --family dinov3 --repo /path/dinov3 \\
        --weights /path/vitb16.pth
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from metrics import segmentation as pe
import ablate_labels as ab
import train_probe as tp

# The six figures a threshold decides, in the order the paper reports them.
DEPENDENT = ("precision", "recall", "f1", "iou", "dice", "ap50", "ap75", "mAP")
FREE = ("ap", "auc")


def run_split(recs, tr, te, cells):
    """One model, scored at a training-fitted and a test-fitted threshold."""
    from sklearn.linear_model import LogisticRegression

    Xtr, Ytr, Wtr = ab.train_matrix(recs, tr, "full", ab.POS_T, ab.NEG_T)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(Xtr, Ytr, sample_weight=ab.balance(Ytr, Wtr))

    honest_t, _ = pe.best_f1_threshold(Ytr, clf.predict_proba(Xtr)[:, 1])

    # The test-fitted threshold needs the test scores, which is the whole
    # problem, so it is computed here only to quantify what it was worth.
    ys, ps = [], []
    for j, keep, y in cells:
        ys.append(y[keep])
        ps.append(clf.predict_proba(recs[j]["feat"])[:, 1][keep])
    published_t, _ = pe.best_f1_threshold(np.concatenate(ys), np.concatenate(ps))

    out = {}
    for name, thr in (("honest", honest_t), ("published", published_t)):
        pm, mm, im, _ = ab.score(clf, recs, cells, thr)
        out[name] = {
            "threshold": round(float(thr), 3),
            "ap": pm["ap"], "auc": pm["auc"],
            "precision": pm["precision"], "recall": pm["recall"], "f1": pm["f1"],
            "iou": mm["mean_iou"], "dice": mm["mean_dice"],
            "ap50": im["AP_50"], "ap75": im["AP_75"], "mAP": im["mAP_50_95"],
            "n_pred": im["n_pred_instances"], "n_gt": im["n_gt_instances"],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--tiles", type=Path, required=True)
    ap.add_argument("--crib", type=Path, default=None)
    ap.add_argument("--blocks", type=Path, default=None)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--family", choices=("dinov3", "dinov2"), default="dinov3")
    ap.add_argument("--arch", default=None, help="such as dinov3_vitl16, see ablate_labels.py")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--img-size", type=int, default=448)
    ap.add_argument("--splits", nargs="+", default=["frame", "blocks"],
                    choices=("frame", "blocks"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--cache", type=Path, default=Path(".feature_cache"))
    ap.add_argument("--out", type=Path, default=Path("threshold_out"))
    args = ap.parse_args()
    args.variants = ["full"]          # build_records only needs the annotated tiles
    args.limit = None

    shapes_by_tile = tp.read_cvat_zips(args.zips)
    tiles = tp.index_tiles(args.tiles)
    blocks = tp.read_blocks(args.blocks)
    crib = tp.read_marker_boxes(args.crib) if args.crib else {}
    names = [n for n in sorted(shapes_by_tile) if n in tiles]
    print(f"dataset {args.dataset}, annotated tiles {len(names)}")

    recs = ab.build_records(names, tiles, shapes_by_tile, crib, args)
    groups = np.array([tp.group_of(r["name"], blocks) for r in recs])

    rows = []
    for name, holdout, seed, tr, te in ab.splits_for(recs, groups, args):
        cells = ab.eval_pack(recs, te)
        label = f"{name}{' ' + holdout if holdout else ''}, seed {seed}"
        res = run_split(recs, tr, te, cells)
        rows.append({"dataset": args.dataset, "split": name, "holdout": holdout,
                     "seed": seed, "test_tiles": len(te), **
                     {f"{k}_{m}": res[k][m] for k in res for m in res[k]}})
        print(f"\n{label}")
        print(f"  threshold          honest {res['honest']['threshold']:.3f}   "
              f"published {res['published']['threshold']:.3f}")
        print(f"  {'metric':<12}{'honest':>9}{'published':>11}{'inflation':>11}")
        for m in FREE:
            print(f"  {m:<12}{res['honest'][m]:>9.3f}{res['published'][m]:>11.3f}"
                  f"{res['published'][m] - res['honest'][m]:>+11.3f}   threshold free")
        for m in DEPENDENT:
            print(f"  {m:<12}{res['honest'][m]:>9.3f}{res['published'][m]:>11.3f}"
                  f"{res['published'][m] - res['honest'][m]:>+11.3f}")

    # ---- the one line this action exists to produce -------------------------- #
    print("\n" + "=" * 72)
    print("INFLATION FROM FITTING THE THRESHOLD ON THE TEST SPLIT")
    print("=" * 72)
    print(f"{'metric':<12}{'mean':>9}{'worst':>9}  over "
          f"{len(rows)} splits of {args.dataset}")
    summary = {}
    for m in FREE + DEPENDENT:
        d = np.array([r[f"published_{m}"] - r[f"honest_{m}"] for r in rows])
        worst = d[np.argmax(np.abs(d))]
        summary[m] = {"mean": float(d.mean()), "worst": float(worst),
                      "min": float(d.min()), "max": float(d.max())}
        tail = "   threshold free" if m in FREE else ""
        print(f"{m:<12}{d.mean():>+9.3f}{worst:>+9.3f}{tail}")

    args.out.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:
        commit = None
    (args.out / f"threshold_{args.dataset}.json").write_text(json.dumps({
        "experiment": "threshold provenance audit (review action A3)",
        "dataset": args.dataset,
        "config": {"backbone": args.family, "arch": args.arch, "img_size": args.img_size,
                   "head": "LogisticRegression(C=1.0), classes balanced through sample weights",
                   "honest": "threshold from the model's own training scores",
                   "published": "threshold from the test scores, best F1"},
        "rows": rows, "inflation": summary,
        "run": {"date": datetime.date.today().isoformat(), "commit": commit},
    }, indent=2))
    with (args.out / f"threshold_{args.dataset}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}/threshold_{args.dataset}.json and .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
