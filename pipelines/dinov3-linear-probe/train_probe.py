"""Stage 2: supervised linear probe on frozen DINOv3 patch tokens.

Takes the CVAT "CVAT for images 1.1" polygon annotations produced in CVAT with
SAM3, turns them into per-patch labels over the frozen backbone's token grid,
and fits a logistic-regression head. This is the supervised counterpart to the
KMeans pseudo-labels in the dinov3-kmeans-cluster pipeline, and reuses the shared
backbone unchanged, so the probe sits on exactly the same features.

    tile + polygons -> mask -> patch-grid coverage -> {pos, neg, ignore}
    frozen ViT patch tokens (N, D) -> L2 norm -> logistic regression -> p(weed)

HOW THE SPLIT IS GROUPED, AND WHY BY FRAME IS NOT ENOUGH
Tiles are cut 8x6 from each 8192x5460 frame, and the bottom tile row is shifted
flush to the edge, so it overlaps the row above by 684px. A random split over
tiles or patches therefore leaks, and grouping by source frame fixes that much.

It does not fix the larger leak. The frames themselves overlap. A Zenmuse P1 at
30m with the 35mm lens covers about 30.8 x 20.5 m of ground and consecutive
frames sit a median 4.1 m apart, so neighbours share 80 percent or more of what
they see. Measured on the wet split, all 13 held-out frames were within 4.2 m
of a training frame, meaning the same individual plants were on both sides and
the score was partly a memory test.

Pass --blocks with the csv from annotations/spatial_blocks.py and the split
groups by patch of ground instead, so held-out ground is ground the model never
saw. Without it the run prints a warning and the number should be read as an
upper bound.

BOUNDARY PATCHES ARE DISCARDED
A patch straddling the polygon edge is neither weed nor background. Patches
between --neg-thresh and --pos-thresh coverage are dropped rather than forced
into a class, which keeps the decision boundary off the annotation's own
uncertainty.

CARDBOARD IS MASKED OUT
The field markers are white cardboard that exists only because this is a
ground-truthing flight. Measured over this set they are 0.12% of mask area, so
excluding them changes little, but a probe that learned "cardboard" would score
well here and fail on any unmarked imagery. Pass --keep-markers to disable.

Usage:
    python train_probe.py --zips '../../datasets/.../processed/batch_*.zip' \
        --tiles '../../datasets/.../processed' --family dinov3 --repo /path/dinov3 \
            --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth
    python train_probe.py ... --family dinov3 --repo /path/dinov3 --weights /path/w.pth
    python train_probe.py ... --limit 20 --dry-run     # label geometry only, no backbone
    python train_probe.py ... --blocks <processed>/frame_blocks.csv   # spatially clean split
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import zipfile
import sys
from pathlib import Path

# backbones/ and metrics/ are shared packages at the repo root, two levels up.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

Image.MAX_IMAGE_PIXELS = None


# --------------------------------------------------------------------------- #
# CVAT annotations -> per-tile shape lists
# --------------------------------------------------------------------------- #
# CVAT exports a SAM3 annotation as whichever shape the annotator saved, and the
# two seasons came back differently. The dry tasks are <polygon> point lists. The
# wet tasks are almost entirely <mask>, CVAT's run-length encoded raster shape,
# which is what SAM3 produces natively when the mask is not converted on the way
# out. Reading only polygons silently dropped 400 of the 409 wet shapes, which
# looks exactly like an unannotated dataset rather than like a bug, so both kinds
# are read here and a shape is one of:
#
#     polygon   list[(x, y)]                     as before, unchanged
#     mask      {"type": "mask", "left", "top", "mask": bool array}
#
# tile_mask() rasterises either, so everything downstream is unaffected.
def decode_cvat_rle(rle: str, width: int, height: int) -> np.ndarray:
    """CVAT mask RLE -> bool array of shape (height, width).

    The counts are row-major over the shape's own bounding box and alternate
    starting with background, so the first number is a run of zeros. A trailing
    background run is often omitted, hence the pad.
    """
    counts = [int(c) for c in rle.replace(" ", "").split(",") if c != ""]
    flat = np.zeros(width * height, dtype=bool)
    pos, value = 0, False
    for c in counts:
        if pos >= flat.size:
            break
        end = min(pos + c, flat.size)
        if value:
            flat[pos:end] = True
        pos, value = end, not value
    return flat.reshape(height, width)


def read_cvat_zips(patterns: list[str]) -> dict[str, list]:
    """Map tile filename -> list of shapes (polygons and/or masks)."""
    out: dict[str, list] = collections.defaultdict(list)
    files: list[str] = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat)))
    if not files:
        raise SystemExit(f"no annotation zips matched: {patterns}")
    for fp in files:
        p = Path(fp)
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                names = [n for n in z.namelist() if n.endswith(".xml")]
                if not names:
                    continue
                root = ET.fromstring(z.read(names[0]))
        else:
            root = ET.parse(p).getroot()
        for im in root.findall("image"):
            name = Path(im.get("name", "")).name
            for poly in im.findall("polygon"):
                pts = [tuple(map(float, xy.split(","))) for xy in poly.get("points").split(";")]
                out[name].append(pts)
            for msk in im.findall("mask"):
                w, h = int(msk.get("width")), int(msk.get("height"))
                out[name].append({
                    "type": "mask",
                    "left": int(msk.get("left", 0)),
                    "top": int(msk.get("top", 0)),
                    "mask": decode_cvat_rle(msk.get("rle", ""), w, h),
                })
    return dict(out)


def read_cvat_tile_names(patterns: list[str]) -> list[str]:
    """Every tile the CVAT tasks contained, annotated or not.

    read_cvat_zips only returns tiles that carry at least one shape, which is
    what training wants. This returns the full task listing instead, so a caller
    can tell the two apart. A tile here with no entry in read_cvat_zips is one
    an annotator saw and drew nothing on, which is not the same as a tile nobody
    was ever shown. Only ablate_labels.py needs the distinction, to test whether
    those tiles work as negatives.
    """
    names: list[str] = []
    files: list[str] = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat)))
    for fp in files:
        p = Path(fp)
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                xmls = [n for n in z.namelist() if n.endswith(".xml")]
                if not xmls:
                    continue
                root = ET.fromstring(z.read(xmls[0]))
        else:
            root = ET.parse(p).getroot()
        for im in root.findall("image"):
            n = Path(im.get("name", "")).name
            if n:
                names.append(n)
    return sorted(set(names))


def shape_counts(shapes_by_tile: dict[str, list]) -> dict[str, int]:
    """How many of each shape kind came back, for reporting."""
    n_poly = sum(1 for v in shapes_by_tile.values() for s in v if not isinstance(s, dict))
    n_mask = sum(1 for v in shapes_by_tile.values() for s in v if isinstance(s, dict))
    return {"polygons": n_poly, "masks": n_mask, "total": n_poly + n_mask}


def read_marker_boxes(crib: Path) -> dict[str, list[tuple[int, int, int, int]]]:
    boxes: dict[str, list] = collections.defaultdict(list)
    if not crib.exists():
        return {}
    for r in csv.DictReader(crib.open()):
        boxes[r["tile"]].append((int(r["marker_x0"]), int(r["marker_y0"]),
                                 int(r["marker_x1"]), int(r["marker_y1"])))
    return dict(boxes)


def index_tiles(root) -> dict[str, Path]:
    """tile filename -> path, searched recursively under one root or several.

    Case insensitive on the extension, because the tiler writes .jpg while the
    DJI originals are .JPG, and a Drive folder often ends up holding a mix. One
    rglob pass rather than one per pattern, since this frequently runs over a
    mounted Drive where every directory listing is a network call.
    """
    roots = [root] if isinstance(root, (str, Path)) else list(root)
    out: dict[str, Path] = {}
    for r in roots:
        for p in Path(r).rglob("*"):
            if p.suffix.lower() in (".jpg", ".jpeg") and p.is_file():
                out.setdefault(p.name, p)
    return out


def source_of(tile_name: str) -> str:
    """DJI_20251118124919_0185_r0_c5.jpg -> DJI_20251118124919_0185"""
    return tile_name.rsplit("_r", 1)[0]


def read_blocks(path) -> dict[str, str]:
    """source frame -> spatial block, as written by annotations/spatial_blocks.py."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    return {r["source"]: r["block"] for r in csv.DictReader(p.open())}


def group_of(tile_name: str, blocks: dict[str, str] | None = None) -> str:
    """The unit a train/test split must not straddle.

    The source frame by default, which stops tiles from one frame landing on
    both sides. That is not enough on this survey. Frames overlap on the ground
    by 80 percent or more, so grouping by frame still puts the same plants in
    train and test, and the held-out score is partly a memory test. Pass a block
    map from spatial_blocks.py and the unit becomes a patch of ground instead.
    """
    src = source_of(tile_name)
    return (blocks or {}).get(src, src)


# --------------------------------------------------------------------------- #
# Masks -> patch-grid labels
# --------------------------------------------------------------------------- #
def tile_mask(size: tuple[int, int], shapes, markers=None) -> np.ndarray:
    """Binary mask at tile resolution, with marker boxes punched back out.

    `shapes` mixes polygon point lists and decoded CVAT masks freely, so one tile
    can hold both kinds. Rasters are OR-ed in at their own offset, and clipped,
    because a SAM3 mask can be saved a pixel or two over the tile edge.
    """
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    rasters = []
    for s in shapes:
        if isinstance(s, dict):
            rasters.append(s)
        else:
            d.polygon(s, fill=1)
    a = np.asarray(m, dtype=np.uint8)
    if rasters:
        a = a.copy()
        W, H = size
        for s in rasters:
            sub = s["mask"]
            x0, y0 = s["left"], s["top"]
            # clip on both sides, so a negative offset trims the raster instead
            # of wrapping the slice around to the far edge of the tile
            sx, sy = max(0, -x0), max(0, -y0)
            x0, y0 = max(0, x0), max(0, y0)
            x1 = min(x0 + sub.shape[1] - sx, W)
            y1 = min(y0 + sub.shape[0] - sy, H)
            if x1 <= x0 or y1 <= y0:
                continue
            a[y0:y1, x0:x1] |= sub[sy: sy + y1 - y0, sx: sx + x1 - x0]
        m = Image.fromarray(a)
        d = ImageDraw.Draw(m)
    if markers:
        for x0, y0, x1, y1 in markers:
            d.rectangle([x0, y0, x1, y1], fill=0)
        a = np.asarray(m, dtype=np.uint8)
    return a


def patch_coverage(mask: np.ndarray, side: int, patch: int) -> np.ndarray:
    """Fraction of each patch covered by the mask, matching preprocess()'s resize."""
    m = Image.fromarray(mask * 255).resize((side, side), Image.BILINEAR)
    a = np.asarray(m, dtype=np.float32) / 255.0
    g = side // patch
    return a.reshape(g, patch, g, patch).mean(axis=(1, 3))


def label_patches(cov: np.ndarray, pos_t: float, neg_t: float) -> np.ndarray:
    """1 positive, 0 negative, -1 ignore."""
    y = np.full(cov.size, -1, dtype=np.int8)
    f = cov.ravel()
    y[f >= pos_t] = 1
    y[f <= neg_t] = 0
    return y


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", nargs="+", required=True, help="CVAT export zips or xml files (globs ok)")
    ap.add_argument("--tiles", type=Path, required=True, help="directory holding the tile jpgs")
    ap.add_argument("--crib", type=Path, default=None, help="tile_markers.csv, for masking cardboard out")
    ap.add_argument("--out", type=Path, default=Path("probe_out"))
    ap.add_argument("--family", choices=("dinov3", "dinov2"), default="dinov3")
    ap.add_argument("--repo", default=None, help="local dinov3 repo (gated weights)")
    ap.add_argument("--weights", default=None, help="dinov3 .pth")
    ap.add_argument("--img-size", type=int, default=768)
    ap.add_argument("--pos-thresh", type=float, default=0.50)
    ap.add_argument("--neg-thresh", type=float, default=0.10)
    ap.add_argument("--folds", type=int, default=5, help="GroupKFold folds over the split unit")
    ap.add_argument("--blocks", type=Path, default=None,
                    help="frame_blocks.csv from annotations/spatial_blocks.py. Groups the split "
                         "by patch of ground rather than by frame, so held-out ground is ground "
                         "the model never saw. Strongly recommended, see group_of()")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N annotated tiles")
    ap.add_argument("--keep-markers", action="store_true", help="do NOT mask cardboard out of the masks")
    ap.add_argument("--dry-run", action="store_true", help="label geometry only, never loads a backbone")
    args = ap.parse_args()

    polys_by_tile = read_cvat_zips(args.zips)
    tiles = index_tiles(args.tiles)
    blocks = read_blocks(args.blocks)
    crib = read_marker_boxes(args.crib) if (args.crib and not args.keep_markers) else {}

    usable = [n for n in sorted(polys_by_tile) if n in tiles]
    missing = [n for n in sorted(polys_by_tile) if n not in tiles]
    if args.limit:
        usable = usable[: args.limit]
    shapes = shape_counts(polys_by_tile)
    print(f"annotated tiles in export : {len(polys_by_tile)}")
    print(f"shapes                    : {shapes['total']}  "
          f"({shapes['polygons']} polygons, {shapes['masks']} masks)")
    print(f"tile images found         : {len(usable)}")
    if blocks:
        n_blk = len({group_of(n, blocks) for n in usable})
        print(f"split unit                : {n_blk} spatial blocks "
              f"(from {len({source_of(n) for n in usable})} frames)")
    else:
        print(f"split unit                : {len({source_of(n) for n in usable})} source frames")
        print("                            WARNING frames overlap on the ground, so this "
              "leaks. See --blocks")
    if missing:
        print(f"WARNING missing images    : {len(missing)} (e.g. {missing[:3]})")
    if not usable:
        raise SystemExit("no annotated tile images found, check --tiles")

    args.out.mkdir(parents=True, exist_ok=True)

    # ---- label geometry, independent of any backbone ----------------------- #
    if args.dry_run:
        patch = 16 if args.family == "dinov3" else 14
        side = max(patch, (args.img_size // patch) * patch)
        pos = neg = ign = 0
        for n in usable:
            with Image.open(tiles[n]) as im:
                size = im.size
            mask = tile_mask(size, polys_by_tile[n], crib.get(n))
            y = label_patches(patch_coverage(mask, side, patch), args.pos_thresh, args.neg_thresh)
            pos += int((y == 1).sum()); neg += int((y == 0).sum()); ign += int((y == -1).sum())
        tot = pos + neg + ign
        print(f"\ngrid {side//patch}x{side//patch} per tile, patch {patch}px")
        print(f"positive patches : {pos:>8}  ({100*pos/tot:.1f}%)")
        print(f"negative patches : {neg:>8}  ({100*neg/tot:.1f}%)")
        print(f"ignored boundary : {ign:>8}  ({100*ign/tot:.1f}%)")
        print(f"split groups     : {len({group_of(n, blocks) for n in usable})}")
        print("\nDRY RUN, no backbone loaded and no model trained")
        return 0

    # ---- features ---------------------------------------------------------- #
    from backbones import dino as vf  # noqa: E402  (deferred, needs torch)

    model, meta = vf.load_backbone(family=args.family, repo=args.repo, weights=args.weights)
    X, Y, G = [], [], []
    for i, n in enumerate(usable, 1):
        feats, (gh, gw) = vf.patch_features(model, str(tiles[n]), meta, img_size=args.img_size)
        feats = np.asarray(feats, dtype=np.float32)
        feats /= (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
        with Image.open(tiles[n]) as im:
            size = im.size
        mask = tile_mask(size, polys_by_tile[n], crib.get(n))
        cov = patch_coverage(mask, gh * meta["patch"], meta["patch"])
        if cov.shape != (gh, gw):                      # non-square grid, recompute
            cov = np.asarray(Image.fromarray(mask * 255).resize((gw, gh), Image.BILINEAR),
                             dtype=np.float32) / 255.0
        y = label_patches(cov, args.pos_thresh, args.neg_thresh)
        keep = y >= 0
        X.append(feats[keep]); Y.append(y[keep]); G.extend([group_of(n, blocks)] * int(keep.sum()))
        if i % 20 == 0 or i == len(usable):
            print(f"  features {i}/{len(usable)}")

    X = np.concatenate(X); Y = np.concatenate(Y); G = np.asarray(G)
    print(f"\npatches kept     : {len(Y)}  positive {int(Y.sum())} ({100*Y.mean():.1f}%)")
    print(f"feature dim      : {X.shape[1]}   split groups: {len(set(G))}")

    # ---- cross-validated probe, grouped by source frame -------------------- #
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

    folds = min(args.folds, len(set(G)))
    gkf = GroupKFold(n_splits=folds)
    rows = []
    for k, (tr, te) in enumerate(gkf.split(X, Y, groups=G), 1):
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
        clf.fit(X[tr], Y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        rows.append({
            "fold": k,
            "test_frames": len(set(G[te])),
            "ap": float(average_precision_score(Y[te], p)),
            "auc": float(roc_auc_score(Y[te], p)),
            "f1": float(f1_score(Y[te], (p >= 0.5).astype(int))),
        })
        print(f"  fold {k}: AP={rows[-1]['ap']:.3f}  AUC={rows[-1]['auc']:.3f}  F1={rows[-1]['f1']:.3f}")

    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("ap", "auc", "f1")}
    std = {k: float(np.std([r[k] for r in rows])) for k in ("ap", "auc", "f1")}
    print(f"\ngrouped {folds}-fold: AP={mean['ap']:.3f}+-{std['ap']:.3f}  "
          f"AUC={mean['auc']:.3f}+-{std['auc']:.3f}  F1={mean['f1']:.3f}+-{std['f1']:.3f}")

    final = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(X, Y)
    import joblib
    joblib.dump({"clf": final, "family": args.family, "img_size": args.img_size,
                 "patch": meta["patch"], "l2_normalized": True}, args.out / "probe.joblib")
    # Provenance matters as much as the numbers. A results page that cannot say
    # which backbone, which resolution and which commit produced a figure is
    # not reproducible, so the config travels with the metrics.
    import datetime, subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:
        commit = None
    (args.out / "metrics.json").write_text(json.dumps({
        "pipeline": "dinov3-linear-probe",
        "config": {
            "backbone": args.family,
            "arch": meta.get("arch"),
            "img_size": args.img_size,
            "patch": meta["patch"],
            "grid": f"{args.img_size // meta['patch']}x{args.img_size // meta['patch']}",
            "head": "LogisticRegression(C=1.0, class_weight=balanced)",
            "pos_thresh": args.pos_thresh,
            "neg_thresh": args.neg_thresh,
            "markers_masked": not args.keep_markers,
            "split": f"GroupKFold({folds}) over "
                     f"{'spatial blocks' if blocks else 'source frames'}",
        },
        "data": {
            "tiles": len(usable), "frames": len({source_of(n) for n in usable}),
            "split_groups": len(set(G)), "grouped_by": "spatial_block" if blocks else "source_frame",
            "shapes": shapes,
            "patches": int(len(Y)), "positive_rate": round(float(Y.mean()), 4),
        },
        "folds": rows, "mean": mean, "std": std,
        "run": {"date": datetime.date.today().isoformat(), "commit": commit},
    }, indent=2))
    print(f"\nwrote {args.out/'probe.joblib'} and {args.out/'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
