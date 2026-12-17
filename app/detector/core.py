"""Chinee apple detection: image in, plants out. No web code lives here.

The model is the paper's: frozen DINOv3 ViT-B/16 and a logistic-regression probe
on its patch tokens, one probe per season, written by app/fit_probes.py.

Images are read the way the training data was made. A 1024 px tile (or anything
up to 1.5x that) is scored as one tile. A larger image, such as an 8192 x 5460
drone still, is cut into 1024 px tiles with the last row and column pulled flush
to the edge. Each tile is read at 448 px, a 28 x 28 grid of 16 px patches, so one
cell is about 36.6 source pixels, and the cell probabilities are stitched into
one map, averaged where tiles overlap. Plants come from the paper's
post-processing: threshold, closing of radius 1, a 3 x 3 opening, and anything
under 8 cells dropped.

Depends only on backbones/dino.py from the repo, so this package and
app/models/ are all a deployment needs besides the DINOv3 code and weights.
"""
from __future__ import annotations

import io
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

# Refuse decompression bombs, but leave room for the 45 MP drone stills.
MAX_PIXELS = 120_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

TILE = 1024
SMOOTH, MIN_SIZE = 1, 8
DISPLAY_MAX = 2400
SEASONS = ("wet", "dry")
MODELS = APP / "models"


@dataclass
class Plant:
    id: int
    cells: int
    area_px: int
    area_pct: float
    centre_x: int
    centre_y: int
    bbox: list[int]               # x0, y0, x1, y1 in source pixels
    mean_score: float


@dataclass
class Result:
    season: str
    threshold: float
    min_size: int
    width: int
    height: int
    tiles: int
    seconds: float
    coverage_pct: float
    plants: list[Plant] = field(default_factory=list)
    overlay: Image.Image | None = None
    probability: Image.Image | None = None


def colourise(prob: np.ndarray) -> Image.Image:
    """Probability grid to a magma-like RGB image, without matplotlib."""
    p = np.clip(prob, 0, 1)
    r = np.clip(2.2 * p - 0.3, 0, 1)
    g = np.clip(1.6 * p - 0.55, 0, 1)
    b = np.clip(1.1 * p ** 2 + 0.25 * (1 - p), 0, 1) * (0.4 + 0.6 * p)
    return Image.fromarray((np.stack([r, g, b], -1) * 255).astype(np.uint8))


def cpu_allowance() -> int:
    """CPUs this process may actually use. In a container os.cpu_count() reports the
    whole host, and torch sizes its thread pool from that, so a 4 vCPU replica on a
    64-core host would run 64 threads on 4 CPUs. Reads the cgroup quota instead."""
    import os
    if os.environ.get("DETECT_THREADS"):
        return max(1, int(os.environ["DETECT_THREADS"]))
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            return max(1, int(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def windows(n: int) -> list[int]:
    """Start offsets of 1024 px windows along one side, the last flush to the edge."""
    if n <= TILE * 1.5:
        return [0]
    return [min(i * TILE, n - TILE) for i in range(math.ceil(n / TILE))]


def postprocess(prob: np.ndarray, thresh: float, min_size: int) -> np.ndarray:
    """Label map of plants, numbered 1..n from largest to smallest."""
    mask = prob >= thresh
    if SMOOTH > 0:
        mask = ndi.binary_closing(mask, np.ones((2 * SMOOTH + 1,) * 2, bool), border_value=0)
        mask = ndi.binary_opening(mask, np.ones((3, 3), bool), border_value=0)
    lab, n = ndi.label(mask)
    if n == 0:
        return lab
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    order = [k for k in np.argsort(-sizes[1:]) + 1 if sizes[k] >= min_size]
    remap = np.zeros(n + 1, np.int32)
    remap[order] = np.arange(1, len(order) + 1)
    return remap[lab]


class Detector:
    def __init__(self, repo: str, weights: str, device: str | None = None):
        from backbones import dino as vf
        self.vf = vf
        self.probes = {}
        for s in SEASONS:
            f = MODELS / f"probe_{s}.joblib"
            if not f.exists():
                raise FileNotFoundError(f"{f} is missing, run app/fit_probes.py")
            self.probes[s] = joblib.load(f)
        b = self.probes["wet"]
        self.img_size, self.patch = b["img_size"], b["patch"]
        self.grid = self.img_size // self.patch
        self.model, self.meta = vf.load_backbone(family="dinov3", repo=repo, weights=weights,
                                                 arch=b["arch"], device=device)
        if self.meta["patch"] != self.patch:
            raise RuntimeError(f"patch mismatch, probe {self.patch}, backbone {self.meta['patch']}")
        self._lock = threading.Lock()     # one image at a time on the accelerator
        if self.meta["device"] == "cpu":
            import torch
            torch.set_num_threads(cpu_allowance())

    def card(self) -> dict:
        return {s: {k: v for k, v in b.items() if k != "clf"} for s, b in self.probes.items()}

    def default_threshold(self, season: str) -> float:
        return float(self.probes[season]["thresh"])

    # ------------------------------------------------------------------ #
    def _tile_prob(self, clf, tile: Image.Image) -> np.ndarray:
        feats, (gh, gw) = self.vf.patch_features(self.model, tile, self.meta, img_size=self.img_size)
        return clf.predict_proba(np.asarray(feats, np.float32))[:, 1].reshape(gh, gw)

    def prob_map(self, img: Image.Image, season: str):
        """Cell probabilities for the whole image, source pixels per cell, tiles read."""
        clf = self.probes[season]["clf"]
        W, H = img.size
        xs, ys = windows(W), windows(H)
        if len(xs) == 1 and len(ys) == 1:
            p = self._tile_prob(clf, img)
            return p, (W / p.shape[1], H / p.shape[0]), 1
        cs = TILE / self.grid
        acc = np.zeros((math.ceil(H / cs), math.ceil(W / cs)), np.float32)
        cnt = np.zeros_like(acc)
        for y in ys:
            for x in xs:
                p = self._tile_prob(clf, img.crop((x, y, x + TILE, y + TILE)))
                r0, c0 = round(y / cs), round(x / cs)
                r1, c1 = min(r0 + p.shape[0], acc.shape[0]), min(c0 + p.shape[1], acc.shape[1])
                acc[r0:r1, c0:c1] += p[:r1 - r0, :c1 - c0]
                cnt[r0:r1, c0:c1] += 1
        return acc / np.maximum(cnt, 1), (cs, cs), len(xs) * len(ys)

    def detect(self, img: Image.Image, season: str, threshold: float | None = None,
               min_size: int = MIN_SIZE, images: bool = True) -> Result:
        if season not in self.probes:
            raise ValueError(f"season must be one of {SEASONS}")
        thr = self.default_threshold(season) if threshold is None else float(threshold)
        img = img.convert("RGB")
        t0 = time.time()
        with self._lock:
            prob, (cx, cy), ntiles = self.prob_map(img, season)
        lab = postprocess(prob, thr, int(min_size))
        W, H = img.size
        plants = []
        for k, sl in enumerate(ndi.find_objects(lab), 1):
            if sl is None:
                continue
            m = lab[sl] == k
            cells = int(m.sum())
            r, c = ndi.center_of_mass(m)
            plants.append(Plant(
                id=k, cells=cells, area_px=int(cells * cx * cy),
                area_pct=round(100 * cells * cx * cy / (W * H), 3),
                centre_x=int((sl[1].start + c + 0.5) * cx), centre_y=int((sl[0].start + r + 0.5) * cy),
                bbox=[int(sl[1].start * cx), int(sl[0].start * cy),
                      min(W, int(sl[1].stop * cx)), min(H, int(sl[0].stop * cy))],
                mean_score=round(float(prob[sl][m].mean()), 4)))
        res = Result(season=season, threshold=round(thr, 4), min_size=int(min_size),
                     width=W, height=H, tiles=ntiles, seconds=0.0,
                     coverage_pct=round(min(100.0, 100 * (lab > 0).sum() * cx * cy / (W * H)), 3),
                     plants=plants)
        if images:
            res.overlay, res.probability = render(img, prob, lab, (cx, cy))
        res.seconds = round(time.time() - t0, 2)
        return res


def render(img: Image.Image, prob: np.ndarray, lab: np.ndarray, cell_px):
    """Overlay with numbered plants, and a probability heatmap, scaled for display."""
    W, H = img.size
    s = min(1.0, DISPLAY_MAX / max(W, H))
    dw, dh = max(1, round(W * s)), max(1, round(H * s))
    base = np.asarray(img.resize((dw, dh), Image.BILINEAR)).copy()
    gh, gw = lab.shape
    fw, fh = round(gw * cell_px[0] * s), round(gh * cell_px[1] * s)
    big = np.asarray(Image.fromarray(lab.astype(np.int32)).resize((fw, fh), Image.NEAREST))[:dh, :dw]
    if big.shape != (dh, dw):
        big = np.pad(big, ((0, dh - big.shape[0]), (0, dw - big.shape[1])))
    m = big > 0
    edge = ndi.binary_dilation(m, np.ones((5, 5), bool)) & ~m
    base[m] = (0.55 * base[m] + 0.45 * np.array([0, 220, 90])).astype(np.uint8)
    base[edge] = (255, 230, 0)
    out = Image.fromarray(base)
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.load_default(size=max(14, dw // 60))
    except TypeError:
        font = ImageFont.load_default()
    for k, sl in enumerate(ndi.find_objects(big), 1):
        if sl is None:
            continue
        d.rectangle([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop], outline=(255, 230, 0), width=2)
        d.text((sl[1].start + 4, sl[0].start + 2), str(k), fill=(255, 255, 255), font=font,
               stroke_width=3, stroke_fill=(0, 0, 0))
    heat = colourise(prob).resize((fw, fh), Image.BILINEAR).crop((0, 0, dw, dh))
    return out, heat


def open_image(data: bytes) -> Image.Image:
    """Decode an upload, refusing anything that is not a plain raster image."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(data))
        # MPO is how DJI drones save stills: a JPEG with an embedded preview.
        # Only the first frame, the full photo, is read.
        if img.format not in ("JPEG", "MPO", "PNG", "TIFF", "WEBP"):
            raise ValueError(f"unsupported format {img.format}")
        img.load()
    except Image.DecompressionBombError as e:
        raise ValueError(f"image is larger than {MAX_PIXELS // 1_000_000} MP") from e
    except Exception as e:
        raise ValueError(f"not a readable image: {e}") from e
    return img
