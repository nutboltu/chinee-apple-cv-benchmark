"""Review actions A5 (a light decoder on frozen DINOv3) and A26 (zero-shot baselines).

Both are scored exactly as the probe is: the A1-frozen labels (ternary rule at 0.50 and
0.10, markers punched out), patch AP on cells outside the ignore band, mask IoU and
component mAP on every cell, and a decision threshold fitted on training cells only.
The review notebook (dinov3_review_colab.ipynb) calls these on Colab.

A5. TokenDecoder reads the 28 x 28 grid of frozen ViT-B/16 tokens and predicts one
logit per cell, so it is scored on the same cells as the probe. It differs from the
probe only in seeing a 5 x 5 neighbourhood of tokens through two 3 x 3 convolutions,
which tests whether spatial context adds anything over a per-token linear readout.
It trains on the same cells as the probe (ignore band out, unannotated tiles unused),
with the same class balance, full batch, Adam, a fixed number of epochs and no
validation, so nothing is picked on test.

A26. Training-free baselines. A text prompt finds candidate plants, each candidate
becomes a mask, and each 28 x 28 cell takes the highest mask-coverage x score over
candidates (the mapping the YOLO11 rows use). Grounding DINO boxes prompted SAM, and
SAM3 prompted with text directly. Only the threshold is fitted, on training cells.

Thinning (strengthens contribution 1, the positive-unlabelled rule). On the nearly fully
annotated wet set, hide the outlines of part of the training tiles and compare the PU
rule (hidden tiles left out) with the naive rule (hidden tiles used as background), at
several annotated fractions and random draws, on the unchanged fully labelled test set.
Part B hides outlines inside annotated tiles instead, the dry season's situation, where
the PU rule cannot help, to mark where the rule stops working.
"""
from __future__ import annotations

import numpy as np

import ablate_labels as ab
from metrics import segmentation as pe

GRID = 28


# --------------------------------------------------------------------------- #
# Scoring, identical to the probe's
# --------------------------------------------------------------------------- #
def score_probs(recs, te, probs, thr):
    cells = ab.eval_pack(recs, te)
    ys, ps, tl = [], [], []
    for (j, keep, y), prob in zip(cells, probs):
        prob = np.asarray(prob, np.float64).ravel()
        ys.append(y[keep]); ps.append(prob[keep])
        tl.append({"prob": prob.reshape(GRID, GRID), "gt": recs[j]["cov"] >= 0.5,
                   "gt_instances": recs[j]["inst"]})
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pm = pe.patch_metrics(Y, P, thr)
    mm = pe.mask_metrics(tl, thr)
    im = pe.instance_map(tl, thr, min_size=8, smooth=1)
    return {"ap": pm["ap"], "auc": pm["auc"], "precision": pm["precision"], "recall": pm["recall"],
            "f1": pm["f1"], "iou": mm["mean_iou"], "dice": mm["mean_dice"], "mAP": im["mAP_50_95"],
            "ap50": im["AP_50"], "ap75": im["AP_75"], "n_pred": im["n_pred_instances"],
            "n_gt": im["n_gt_instances"], "threshold": float(thr), "eval_cells": int(len(Y))}


def train_threshold(recs, tr, probs):
    """Best-F1 threshold on the training cells, under the probe's ternary rule."""
    ys, ps = [], []
    for j, p in zip(tr, probs):
        y = ab._ternary(recs[j]["cov"], ab.POS_T, ab.NEG_T); k = y >= 0
        ys.append(y[k]); ps.append(np.asarray(p, np.float64).ravel()[k])
    thr, _ = pe.best_f1_threshold(np.concatenate(ys), np.concatenate(ps))
    return float(thr)


# --------------------------------------------------------------------------- #
# A5. A light convolutional decoder on the frozen token grid
# --------------------------------------------------------------------------- #
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def make_decoder(dim=768, hidden=128):
    torch, nn = _torch()
    return nn.Sequential(
        nn.Conv2d(dim, hidden, 1), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
        nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
        nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
        nn.Conv2d(hidden, 1, 1))


def _stack(recs, idx, device):
    torch, _ = _torch()
    X = np.stack([recs[j]["feat"].reshape(GRID, GRID, -1) for j in idx]).astype(np.float32)
    Y = np.stack([ab._ternary(recs[j]["cov"], ab.POS_T, ab.NEG_T).reshape(GRID, GRID) for j in idx])
    return (torch.from_numpy(X).permute(0, 3, 1, 2).to(device),
            torch.from_numpy(Y.astype(np.float32)).to(device))


def train_decoder(recs, tr, seed=0, epochs=300, lr=1e-3, weight_decay=1e-4, device="cpu",
                  hidden=128, flip_aug=True):
    """Fit on the training tiles' cells outside the ignore band. Returns (model, threshold)."""
    torch, nn = _torch()
    torch.manual_seed(seed); np.random.seed(seed)
    X, Y = _stack(recs, tr, device)
    keep = Y >= 0
    pos, neg = float((Y == 1).sum()), float((Y == 0).sum())
    w = torch.where(Y == 1, torch.tensor(0.5 * (pos + neg) / max(pos, 1.0), device=device),
                    torch.tensor(0.5 * (pos + neg) / max(neg, 1.0), device=device)) * keep
    model = make_decoder(X.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        model.train()
        xb, yb, wb = X, Y, w
        if flip_aug:   # nadir imagery has no canonical up, so flips and quarter turns are free
            k = int(torch.randint(0, 4, (1,)))
            xb, yb, wb = (torch.rot90(t, k, dims=(-2, -1)) for t in (xb, yb, wb))
            if torch.rand(1) < 0.5:
                xb, yb, wb = (torch.flip(t, dims=(-1,)) for t in (xb, yb, wb))
        logit = model(xb)[:, 0]
        loss = (lossf(logit, yb.clamp(min=0)) * wb).sum() / wb.sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    probs = predict_decoder(model, recs, tr, device)
    return model, train_threshold(recs, tr, probs)


def predict_decoder(model, recs, idx, device="cpu", batch=64):
    torch, _ = _torch()
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            X, _ = _stack(recs, idx[i:i + batch], device)
            out.append(torch.sigmoid(model(X)[:, 0]).cpu().numpy())
    p = np.concatenate(out)
    return [q.ravel() for q in p]


def n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# --------------------------------------------------------------------------- #
# A26. Zero-shot, text-prompted baselines
# --------------------------------------------------------------------------- #
def masks_to_grid(masks, scores, size=1024):
    """(N, H, W) masks in [0, 1] and N scores -> 28 x 28 map of max coverage x score."""
    from PIL import Image
    prob = np.zeros((GRID, GRID), np.float32)
    for m, s in zip(masks, scores):
        m = np.asarray(m, np.float32)
        g = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((GRID, GRID), Image.BOX),
                       np.float32) / 255.0
        prob = np.maximum(prob, g * float(s))
    return prob


class GroundingDinoSam:
    """Grounding DINO boxes from a text prompt, each box turned into a mask by SAM."""

    def __init__(self, prompt="shrub. bush. tree.", box_threshold=0.15, text_threshold=0.15,
                 gdino="IDEA-Research/grounding-dino-base", sam="facebook/sam-vit-base", device="cuda"):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel,
                                  SamProcessor)
        self.torch, self.device = torch, device
        self.prompt, self.bt, self.tt = prompt, box_threshold, text_threshold
        self.gp = AutoProcessor.from_pretrained(gdino)
        self.gm = AutoModelForZeroShotObjectDetection.from_pretrained(gdino).to(device).eval()
        self.sp = SamProcessor.from_pretrained(sam)
        self.sm = SamModel.from_pretrained(sam).to(device).eval()
        self.config = {"prompt": prompt, "box_threshold": box_threshold,
                       "text_threshold": text_threshold, "detector": gdino, "segmenter": sam}

    def __call__(self, img):
        torch = self.torch
        with torch.no_grad():
            inp = self.gp(images=img, text=self.prompt, return_tensors="pt").to(self.device)
            out = self.gm(**inp)
            kw = dict(text_threshold=self.tt, target_sizes=[img.size[::-1]])
            try:
                res = self.gp.post_process_grounded_object_detection(out, inp.input_ids,
                                                                     threshold=self.bt, **kw)[0]
            except TypeError:
                res = self.gp.post_process_grounded_object_detection(out, inp.input_ids,
                                                                     box_threshold=self.bt, **kw)[0]
            boxes, scores = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
            if len(boxes) == 0:
                return np.zeros((GRID, GRID), np.float32), 0
            si = self.sp(img, input_boxes=[boxes.tolist()], return_tensors="pt").to(self.device)
            so = self.sm(**si, multimask_output=False)
            masks = self.sp.image_processor.post_process_masks(
                so.pred_masks.cpu(), si["original_sizes"].cpu(), si["reshaped_input_sizes"].cpu())[0]
            masks = masks[:, 0].numpy().astype(np.float32)
        return masks_to_grid(masks, scores, img.size[0]), int(len(boxes))


class Sam3Text:
    """SAM3 prompted with text alone, the model used to draft the annotations, without the
    human correction. Needs the gated facebook/sam3 weights and a Hugging Face token."""

    def __init__(self, prompt="shrub", threshold=0.05, model="facebook/sam3", device="cuda",
                 token=None):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch, self.device, self.prompt, self.thr = torch, device, prompt, threshold
        self.p = Sam3Processor.from_pretrained(model, token=token)
        self.m = Sam3Model.from_pretrained(model, token=token).to(device).eval()
        self.config = {"prompt": prompt, "score_threshold": threshold, "model": model}

    def __call__(self, img):
        torch = self.torch
        with torch.no_grad():
            inp = self.p(images=img, text=self.prompt, return_tensors="pt").to(self.device)
            out = self.m(**inp)
            res = self.p.post_process_instance_segmentation(
                out, threshold=self.thr, mask_threshold=0.5,
                target_sizes=inp.get("original_sizes").tolist())[0]
        masks = res["masks"].cpu().numpy().astype(np.float32) if len(res["masks"]) else []
        scores = res["scores"].cpu().numpy() if len(res["scores"]) else []
        if len(scores) == 0:
            return np.zeros((GRID, GRID), np.float32), 0
        return masks_to_grid(masks, scores, img.size[0]), int(len(scores))


# --------------------------------------------------------------------------- #
# Thinning: the positive-unlabelled rule as annotation gets sparser
# --------------------------------------------------------------------------- #
def _fit_lr(X, Y, W):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(X, Y, sample_weight=ab.balance(Y, W))
    thr, _ = pe.best_f1_threshold(Y, clf.predict_proba(X)[:, 1])
    return clf, float(thr)


def _cells(feat, y):
    k = y >= 0
    return feat[k], y[k]


def _shape_cov(r):
    """Per-shape coverage maps, markers punched out. The notebook stores them as
    'shape_cov'. Without them, fall back to each shape's 0.5-coverage mask."""
    sc = r.get("shape_cov")
    if sc is None:
        sc = [m.astype(np.float32) for m in r["inst"]]
    return [np.asarray(c, np.float32) for c in sc]


def _fit_score(recs, te, Xs, Ys):
    X, Y = np.concatenate(Xs), np.concatenate(Ys)
    clf, thr = _fit_lr(X, Y, np.ones(len(Y), np.float32))
    probs = [clf.predict_proba(recs[j]["feat"])[:, 1] for j in te]
    return score_probs(recs, te, probs, thr)


def thin_tiles(recs, tr, te, fracs=(1.0, 0.75, 0.5, 0.25, 0.10), draws=5, seed=0):
    """Part A. Keep a fraction of training tiles annotated, hide the rest.
    PU rule: hidden tiles unused. Naive rule: hidden tiles' cells all background."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in fracs:
        for d in range(draws if f < 1.0 else 1):
            n = max(1, int(round(f * len(tr))))
            kept = np.sort(rng.choice(tr, n, replace=False)) if f < 1.0 else np.asarray(tr)
            hidden = np.setdiff1d(tr, kept)
            Xs, Ys = [], []
            for j in kept:
                x, y = _cells(recs[j]["feat"], ab._ternary(recs[j]["cov"], ab.POS_T, ab.NEG_T))
                Xs.append(x); Ys.append(y)
            pu = _fit_score(recs, te, Xs, Ys)
            row = {"part": "A tiles", "fraction": f, "draw": d, "tiles_kept": int(len(kept)),
                   "tiles_hidden": int(len(hidden)),
                   "shapes_kept": int(sum(len(recs[j]["inst"]) for j in kept)), "pu": pu}
            if len(hidden):
                Xn, Yn = list(Xs), list(Ys)
                for j in hidden:
                    Xn.append(recs[j]["feat"]); Yn.append(np.zeros(recs[j]["feat"].shape[0], np.int8))
                row["naive"] = _fit_score(recs, te, Xn, Yn)
                row["gain"] = {k: row["pu"][k] - row["naive"][k] for k in ("ap", "iou", "mAP", "f1")}
            rows.append(row)
    return rows


def thin_shapes(recs, tr, te, fracs=(1.0, 0.75, 0.5, 0.25), draws=5, seed=0):
    """Part B. Every training tile stays annotated, but only a fraction of its outlines
    is kept (at least one per tile). Hidden plants inside annotated tiles become
    background under any rule, as on the dry set, so the PU rule cannot help here."""
    rng = np.random.default_rng(seed)
    rows = []
    for f in fracs:
        for d in range(draws if f < 1.0 else 1):
            Xs, Ys, kept_n, total = [], [], 0, 0
            for j in tr:
                r = recs[j]; sc = _shape_cov(r); total += len(sc)
                if f < 1.0 and len(sc) > 1:
                    n = max(1, int(round(f * len(sc))))
                    keep = rng.choice(len(sc), n, replace=False)
                    cov = np.clip(np.sum([sc[i] for i in keep], axis=0), 0, 1)
                    kept_n += n
                else:
                    cov = r["cov"]; kept_n += len(sc)
                x, y = _cells(r["feat"], ab._ternary(cov, ab.POS_T, ab.NEG_T))
                Xs.append(x); Ys.append(y)
            rows.append({"part": "B outlines", "fraction": f, "draw": d, "tiles_kept": int(len(tr)),
                         "shapes_kept": int(kept_n), "shapes_total": int(total),
                         "pu": _fit_score(recs, te, Xs, Ys)})
    return rows
