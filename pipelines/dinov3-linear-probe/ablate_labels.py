"""Does the boundary-aware label transfer actually earn its place?

The probe's claimed contribution is not the head. A logistic regression on
frozen DINO tokens is DINOv3's own evaluation protocol, and ignoring boundary
pixels is standard practice, from the PASCAL VOC void label to the Cityscapes
ignore index. What the pipeline claims as new is the particular transfer rule.

    plant      patch coverage >= pos_thresh
    background patch coverage <= neg_thresh
    ignore     everything between, dropped rather than forced into a class
    markers    the cardboard punched out of the mask before any of that
    unlabelled tiles nobody annotated, never used as background

Section 4.2 of the paper asserts that forcing edge cells into a class
"distorts the decision surface" and that the ternary rule gives "a much cleaner
training signal". Neither was ever measured. This script measures it.

HOW THE COMPARISON IS KEPT FAIR

Only the TRAINING labels change. The evaluation labels are built once per split
from the full rule and then frozen, so every variant is scored against exactly
the same cells, the same tile masks and the same ground-truth instances. Scoring
each variant against labels re-derived under its own rule would measure the
labels moving, not the model, and an easier label set would look like a better
model.

The decision threshold is chosen on the TRAINING cells of each variant, never on
the test split. Patch AP and ROC AUC need no threshold at all and are the
headline numbers here. This also keeps the ablation clear of the test-set tuning
that action A3 is about.

Features are extracted once per tile and cached on disk, so the backbone runs
once and the fifteen or so variants cost only their logistic fits. The cache is
keyed by dataset, family and input size, and is reused by any later experiment
that wants the same tokens.

Usage:
    P=../../datasets/matured-wet-30m/processed
    python ablate_labels.py --zips "$P/wet_batch_*.zip" --tiles $P \\
        --crib $P/tile_markers.csv --blocks $P/frame_blocks.csv \\
        --family dinov3 --repo /path/dinov3 --weights /path/vitb16.pth \\
        --dataset matured-wet-30m --out ablation_out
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
from PIL import Image

from metrics import segmentation as pe
import train_probe as tp

Image.MAX_IMAGE_PIXELS = None

POS_T, NEG_T = 0.50, 0.10          # the published rule, and the fixed eval rule


# --------------------------------------------------------------------------- #
# Per-tile records, cached
# --------------------------------------------------------------------------- #
# A record carries everything any variant could need, so the backbone never runs
# twice. Two coverage maps are kept, one with the cardboard punched out of the
# mask and one with it left in, because "markers not ignored" is one of the
# variants and re-rasterising later would need the polygons again.
def _centre_labels(mask: np.ndarray, side: int, patch: int) -> np.ndarray:
    """The label of each cell's centre pixel, on the same resized mask.

    Nearest neighbour on purpose. Bilinear would blend neighbouring pixels back
    in and the variant would stop being a centre-pixel rule.
    """
    m = np.asarray(Image.fromarray(mask * 255).resize((side, side), Image.NEAREST))
    g = side // patch
    off = patch // 2
    return (m[off::patch, off::patch][:g, :g] > 127)


def _record(name, tile_path, shapes, markers, model, meta, img_size):
    from backbones import dino as vf
    feat, (gh, gw) = vf.patch_features(model, str(tile_path), meta, img_size=img_size)
    feat = np.asarray(feat, dtype=np.float32)
    feat /= (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
    with Image.open(tile_path) as im:
        size = im.size
    patch = meta["patch"]
    side = gh * patch
    masked = tp.tile_mask(size, shapes, markers)
    kept = tp.tile_mask(size, shapes, None)
    inst = []
    for s in shapes:
        g = tp.patch_coverage(tp.tile_mask(size, [s], markers), side, patch) >= 0.5
        if g.any():
            inst.append(g)
    return {
        "name": name,
        "feat": feat,
        "cov": tp.patch_coverage(masked, side, patch),
        "cov_keep": tp.patch_coverage(kept, side, patch),
        "centre": _centre_labels(masked, side, patch),
        "inst": inst,
        "grid": (gh, gw),
        "src": tp.source_of(name),
        "annotated": bool(shapes),
    }


def _cache_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / (name.rsplit(".", 1)[0] + ".npz")


def _save(path: Path, r: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gh, gw = r["grid"]
    inst = (np.stack(r["inst"]).astype(np.uint8) if r["inst"]
            else np.zeros((0, gh, gw), dtype=np.uint8))
    np.savez_compressed(
        path,
        feat=r["feat"].astype(np.float32), cov=r["cov"].astype(np.float32),
        cov_keep=r["cov_keep"].astype(np.float32), centre=r["centre"].astype(np.uint8),
        inst=inst, grid=np.asarray(r["grid"]), annotated=np.asarray(int(r["annotated"])),
    )


def _load(path: Path, name: str) -> dict:
    z = np.load(path)
    gh, gw = (int(v) for v in z["grid"])
    return {
        "name": name,
        "feat": np.ascontiguousarray(z["feat"], dtype=np.float32),
        "cov": z["cov"], "cov_keep": z["cov_keep"],
        "centre": z["centre"].astype(bool),
        "inst": [m.astype(bool) for m in z["inst"]],
        "grid": (gh, gw), "src": tp.source_of(name),
        "annotated": bool(int(z["annotated"])),
    }


def cache_key(args) -> str:
    """Cache directory name, stable across runs that share a backbone.

    The family alone is not enough once more than one architecture of a family
    is in play, since dinov3_vitb16 and dinov3_vitl16 produce different tokens
    on the same grid and would overwrite each other. The family name is kept
    when the architecture is that family's default, so caches written before
    --arch existed stay valid.
    """
    from backbones.dino import FAMILY_DEFAULTS
    default = FAMILY_DEFAULTS[args.family]["arch"]
    arch = getattr(args, "arch", None) or default
    tag = args.family if arch == default else arch
    return f"{args.dataset}_{tag}_{args.img_size}px"


def build_records(names, tiles, shapes_by_tile, crib, args) -> list[dict]:
    """Records for every tile in `names`, from cache where possible."""
    cache = Path(args.cache) / cache_key(args) if args.cache else None
    want = [n for n in names if not (cache and _cache_path(cache, n).exists())]
    print(f"tiles {len(names)}, cached {len(names) - len(want)}, to extract {len(want)}")

    model = meta = None
    if want:
        from backbones import dino as vf
        model, meta = vf.load_backbone(family=args.family, repo=args.repo,
                                       weights=args.weights,
                                       arch=getattr(args, "arch", None))
        print(f"backbone {meta['arch']} on {meta['device']}")

    recs = []
    for i, n in enumerate(names, 1):
        p = _cache_path(cache, n) if cache else None
        if p and p.exists():
            recs.append(_load(p, n))
        else:
            r = _record(n, tiles[n], shapes_by_tile.get(n, []), crib.get(n),
                        model, meta, args.img_size)
            if p:
                _save(p, r)
            recs.append(r)
        if i % 50 == 0 or i == len(names):
            print(f"  records {i}/{len(names)}")
    return recs


# --------------------------------------------------------------------------- #
# Label variants. Training side only.
# --------------------------------------------------------------------------- #
# Each returns (y, w) per cell, where y is 1, 0 or -1 for drop, and w weights the
# cell. Only `soft` uses a weight other than 1, and it is the one rule that
# cannot be written as a hard label, so it emits a row per class instead.
def _ternary(cov, pos_t, neg_t):
    y = np.full(cov.size, -1, dtype=np.int8)
    f = cov.ravel()
    y[f >= pos_t] = 1
    y[f <= neg_t] = 0
    return y


VARIANTS = {
    "full": "ternary rule, markers punched out, unannotated tiles unused",
    "no_ignore_band": "majority label at 0.50, every cell forced into a class",
    "centre_pixel": "the cell takes the label of its centre pixel",
    "soft_labels": "weighted regression on coverage, no band and no hard label",
    "keep_markers": "cardboard left in the mask instead of punched out",
    "empty_as_negative": "full rule plus unannotated tiles as background",
}


def train_matrix(recs, idx, variant, pos_t=POS_T, neg_t=NEG_T, empty_idx=()):
    """Stack the training cells one variant asks for."""
    X, Y, W = [], [], []

    def add(f, y, w=None):
        k = y >= 0
        if not k.any():
            return
        X.append(f[k]); Y.append(y[k])
        W.append(np.ones(int(k.sum()), np.float32) if w is None else w[k])

    for j in idx:
        r = recs[j]
        if variant == "no_ignore_band":
            add(r["feat"], (r["cov"].ravel() >= 0.50).astype(np.int8))
        elif variant == "centre_pixel":
            add(r["feat"], r["centre"].ravel().astype(np.int8))
        elif variant == "soft_labels":
            c = r["cov"].ravel().astype(np.float32)
            pos, neg = c > 1e-6, c < 1 - 1e-6
            X.append(r["feat"][pos]); Y.append(np.ones(int(pos.sum()), np.int8))
            W.append(c[pos])
            X.append(r["feat"][neg]); Y.append(np.zeros(int(neg.sum()), np.int8))
            W.append(1.0 - c[neg])
        elif variant == "keep_markers":
            add(r["feat"], _ternary(r["cov_keep"], pos_t, neg_t))
        else:                                     # full, empty_as_negative, sweep
            add(r["feat"], _ternary(r["cov"], pos_t, neg_t))

    if variant == "empty_as_negative":
        for j in empty_idx:
            r = recs[j]
            add(r["feat"], np.zeros(r["feat"].shape[0], np.int8))

    return np.concatenate(X), np.concatenate(Y), np.concatenate(W)


def balance(y, w):
    """Equal total weight per class, done in the sample weights.

    For a hard-label variant this is exactly what class_weight="balanced" does,
    so the full rule reproduces the published setting. Soft labels are the reason
    it has to be done by hand. sklearn computes "balanced" from raw row counts,
    and a soft variant has about two rows per cell with nearly equal counts, so
    the factor would come out near 1 and the variant would silently lose the
    class balancing every other variant gets. Weighting here instead puts all of
    them on the same footing.
    """
    w = w.astype(np.float64, copy=True)
    total = w.sum()
    out = np.zeros_like(w)
    for c in (0, 1):
        k = y == c
        mass = w[k].sum()
        out[k] = w[k] * (total / (2.0 * mass)) if mass > 0 else 0.0
    return out


# --------------------------------------------------------------------------- #
# Fixed evaluation, built once per split
# --------------------------------------------------------------------------- #
def eval_pack(recs, idx):
    """The frozen test set. Full rule, and it never changes between variants."""
    cells = []
    for j in idx:
        y = _ternary(recs[j]["cov"], POS_T, NEG_T)
        cells.append((j, y >= 0, y))
    return cells


def score(clf, recs, cells, thresh):
    ys, ps, tl = [], [], []
    for j, keep, y in cells:
        r = recs[j]
        gh, gw = r["grid"]
        prob = clf.predict_proba(r["feat"])[:, 1]
        ys.append(y[keep]); ps.append(prob[keep])
        tl.append({"prob": prob.reshape(gh, gw), "gt": r["cov"] >= 0.5,
                   "gt_instances": r["inst"]})
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pm = pe.patch_metrics(Y, P, thresh)
    mm = pe.mask_metrics(tl, thresh)
    im = pe.instance_map(tl, thresh, min_size=8, smooth=1)
    return pm, mm, im, len(Y)


def fit_and_score(recs, tr, te, cells, variant, pos_t, neg_t, empty_tr, thresh_ref):
    from sklearn.linear_model import LogisticRegression

    Xtr, Ytr, Wtr = train_matrix(recs, tr, variant, pos_t, neg_t, empty_tr)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(Xtr, Ytr, sample_weight=balance(Ytr, Wtr))

    # Threshold from the training split only, and against the full rule's labels
    # so every variant is judged by the same objective. Test data is untouched.
    Xth, Yth = thresh_ref
    thresh, _ = pe.best_f1_threshold(Yth, clf.predict_proba(Xth)[:, 1])

    pm, mm, im, n_cells = score(clf, recs, cells, thresh)
    return {
        "variant": variant, "pos_thresh": pos_t, "neg_thresh": neg_t,
        "train_tiles": len(tr),
        "train_tiles_unannotated": len(empty_tr) if variant == "empty_as_negative" else 0,
        "train_cells": int(len(Ytr)),
        "train_pos_rate": round(float(np.average(Ytr, weights=Wtr)), 4),
        "thresh": round(float(thresh), 3),
        "ap": pm["ap"], "auc": pm["auc"], "precision": pm["precision"],
        "recall": pm["recall"], "f1": pm["f1"],
        "iou": mm["mean_iou"], "dice": mm["mean_dice"],
        "mAP": im["mAP_50_95"], "ap50": im["AP_50"], "ap75": im["AP_75"],
        "n_pred": im["n_pred_instances"], "n_gt": im["n_gt_instances"],
        "test_cells": n_cells,
    }


# --------------------------------------------------------------------------- #
def splits_for(recs, groups, args):
    """(name, holdout, seed, train idx, test idx) for every split asked for."""
    from sklearn.model_selection import GroupShuffleSplit

    ann = np.array([i for i, r in enumerate(recs) if r["annotated"]])
    g = groups[ann]
    out = []
    if "frame" in args.splits:
        src = np.array([recs[i]["src"] for i in ann])
        for seed in args.seeds:
            tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
                          .split(np.zeros(len(ann)), groups=src))
            out.append(("by photograph", "", seed, ann[tr], ann[te]))
    if "blocks" in args.splits:
        for b in sorted(set(g)):
            te = ann[g == b]
            tr = ann[g != b]
            if len(tr) == 0 or len(te) == 0:
                continue
            out.append(("site held out", b, 0, tr, te))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--tiles", type=Path, required=True)
    ap.add_argument("--crib", type=Path, default=None)
    ap.add_argument("--blocks", type=Path, default=None)
    ap.add_argument("--dataset", default="dataset", help="name, used in the cache key and output")
    ap.add_argument("--family", choices=("dinov3", "dinov2"), default="dinov3")
    ap.add_argument("--arch", default=None,
                    help="a specific architecture of that family, such as dinov3_vitl16. "
                         "Defaults to the family's own, dinov3_vitb16. The cache keys on it, "
                         "so two architectures never share tokens")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--img-size", type=int, default=448)
    ap.add_argument("--splits", nargs="+", default=["frame", "blocks"],
                    choices=("frame", "blocks"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="seeds for the by-photograph split, which is the only random one")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    help=f"subset of {list(VARIANTS)}")
    ap.add_argument("--sweep", action="store_true", default=True,
                    help="also sweep the two coverage thresholds")
    ap.add_argument("--no-sweep", dest="sweep", action="store_false")
    ap.add_argument("--pos-sweep", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--neg-sweep", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--cache", type=Path, default=Path(".feature_cache"),
                    help="where cached tokens live, so the backbone runs once")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("ablation_out"))
    args = ap.parse_args()

    shapes_by_tile = tp.read_cvat_zips(args.zips)
    in_tasks = tp.read_cvat_tile_names(args.zips)
    tiles = tp.index_tiles(args.tiles)
    blocks = tp.read_blocks(args.blocks)
    crib = tp.read_marker_boxes(args.crib) if args.crib else {}

    annotated = [n for n in sorted(shapes_by_tile) if n in tiles]
    empty = [n for n in in_tasks if n in tiles and n not in shapes_by_tile]
    if args.limit:
        annotated = annotated[: args.limit]
        empty = empty[: args.limit]
    need_empty = "empty_as_negative" in args.variants
    names = annotated + (empty if need_empty else [])

    print(f"dataset                   {args.dataset}")
    print(f"tiles in the CVAT tasks   {len(in_tasks)}")
    print(f"annotated, with imagery   {len(annotated)}")
    print(f"in a task, nothing drawn  {len(empty)}"
          f"{'' if need_empty else '  (not extracted, variant not requested)'}")
    print(f"shapes                    {tp.shape_counts(shapes_by_tile)['total']}")
    if not blocks:
        print("WARNING no --blocks, so the site held out split cannot be built")

    recs = build_records(names, tiles, shapes_by_tile, crib, args)
    groups = np.array([tp.group_of(r["name"], blocks) for r in recs])
    empty_all = np.array([i for i, r in enumerate(recs) if not r["annotated"]], dtype=int)

    jobs = [(v, POS_T, NEG_T) for v in args.variants]
    if args.sweep:
        jobs += [("threshold_sweep", p, n) for p in args.pos_sweep for n in args.neg_sweep]

    rows = []
    for name, holdout, seed, tr, te in splits_for(recs, groups, args):
        cells = eval_pack(recs, te)
        tr_groups = set(groups[tr])
        empty_tr = np.array([i for i in empty_all if groups[i] in tr_groups], dtype=int)
        label = f"{name}{' ' + holdout if holdout else ''}, seed {seed}"
        print(f"\n{label}")
        print(f"  train {len(tr)} tiles over {len(tr_groups)} groups, "
              f"test {len(te)} tiles over {len(set(groups[te]))}, "
              f"{sum(len(recs[j]['inst']) for j in te)} gt instances")
        Xth, Yth, _ = train_matrix(recs, tr, "full", POS_T, NEG_T)
        thresh_ref = (Xth, Yth)
        for variant, pt, nt in jobs:
            row = fit_and_score(recs, tr, te, cells, variant, pt, nt, empty_tr, thresh_ref)
            row.update({"dataset": args.dataset, "split": name, "holdout": holdout,
                        "seed": seed, "test_tiles": len(te),
                        "train_groups": len(tr_groups)})
            rows.append(row)
            tag = (variant if variant != "threshold_sweep"
                   else f"sweep pos{pt:.2f} neg{nt:.2f}")
            print(f"    {tag:<34} AP={row['ap']:.3f} F1={row['f1']:.3f} "
                  f"IoU={row['iou']:.3f} mAP={row['mAP']:.3f} "
                  f"cells={row['train_cells']}")

    # ---- write out -------------------------------------------------------- #
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:
        commit = None
    payload = {
        "experiment": "label transfer ablation (review action A1)",
        "dataset": args.dataset,
        "config": {
            "backbone": args.family, "arch": args.arch, "img_size": args.img_size,
            "head": "LogisticRegression(C=1.0), classes balanced through sample weights",
            "eval_rule": f"fixed ternary pos {POS_T} neg {NEG_T}, markers punched out",
            "threshold_chosen_on": "training cells, best F1 against the full rule",
            "instance_post": "min_size 8, smooth 1",
            "variants": {k: VARIANTS[k] for k in args.variants},
            "sweep": {"pos": args.pos_sweep, "neg": args.neg_sweep} if args.sweep else None,
        },
        "rows": rows,
        "run": {"date": datetime.date.today().isoformat(), "commit": commit},
    }
    (args.out / f"ablation_{args.dataset}.json").write_text(json.dumps(payload, indent=2))
    with (args.out / f"ablation_{args.dataset}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- the question the action actually asks ----------------------------- #
    # One number per variant, averaged over splits, against the full rule on the
    # same splits. A gain under the paper's own 0.05 resolution limit is not a
    # result and the write-up has to say so.
    print("\n" + "=" * 92)
    print("GAIN OF THE FULL RULE OVER EACH VARIANT, mean over splits, "
          "spread is the range")
    print("=" * 92)
    print(f"{'variant':<34}{'patch AP':>22}{'mask IoU':>18}{'instance mAP':>18}")
    keyed = {}
    for r in rows:
        keyed.setdefault((r["split"], r["holdout"], r["seed"]), {})[
            (r["variant"], r["pos_thresh"], r["neg_thresh"])] = r
    base = {k: v[("full", POS_T, NEG_T)] for k, v in keyed.items()
            if ("full", POS_T, NEG_T) in v}
    summary = []
    for variant, pt, nt in jobs:
        if (variant, pt, nt) == ("full", POS_T, NEG_T):
            continue
        d = {m: [] for m in ("ap", "iou", "mAP")}
        for k, b in base.items():
            r = keyed[k].get((variant, pt, nt))
            if r is None:
                continue
            for m in d:
                d[m].append(b[m] - r[m])
        if not d["ap"]:
            continue
        tag = variant if variant != "threshold_sweep" else f"sweep pos{pt:.2f} neg{nt:.2f}"
        cell = {}
        for m in d:
            a = np.asarray(d[m])
            cell[m] = {"mean": float(a.mean()), "min": float(a.min()),
                       "max": float(a.max()), "n": int(a.size)}
        summary.append({"variant": tag, "gain": cell})
        print(f"{tag:<34}"
              + "".join(f"{cell[m]['mean']:>+9.3f} [{cell[m]['min']:+.3f},{cell[m]['max']:+.3f}]"
                        for m in ("ap", "iou", "mAP")))
    payload["gain_over_variant"] = summary
    payload["resolution_limit_note"] = (
        "Section 5.3 of the paper puts run to run variation at about 0.05, so a "
        "mean gain smaller than that is not resolved by this experiment.")
    (args.out / f"ablation_{args.dataset}.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.out}/ablation_{args.dataset}.json and .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
