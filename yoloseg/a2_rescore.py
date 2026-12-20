"""A2 rescoring: put YOLO11 maps on the probe's cells and bootstrap probe minus YOLO.

The A2 notebook runs each paired YOLO11 run's last.pt over its training and test
tiles (evaluate._infer, 28 x 28 grid) and hands the maps here, together with the
probe's side from splits/a2_probe_pack.npz (written by
pipelines/dinov3-linear-probe/a2_probe_pack.py). Nothing here needs torch.

Scoring rules, all on the same YOLO maps (review action A7):
  R0  as reported: every cell, YOLO's own 28 x 28 ground truth, threshold = best F1
      over every training cell. Reproduces evaluate.py --thresh-from-train.
  R2  the probe's rule: patch AP, AUC and F1 on cells with cover <= 0.10 or >= 0.50,
      markers scored as background, IoU and component mAP on every cell with
      gt = cover >= 0.5. Threshold refitted on YOLO's training cells under the
      same rule, as the probe's head does.
  probe  the published head, scored with R2.

Bootstrap (review action A6): 2000 draws, seed 0, resampling test source frames
with replacement inside each split, the same draw for both models. Patch AP from
the pooled resampled cells, mask IoU as the mean over resampled tiles.
This is review_runs/a2_yolo_rescore_ci.py made self-contained.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score

from metrics import segmentation as pe

POS_T, NEG_T = 0.5, 0.1


def ternary(cov):
    y = np.full(cov.size, -1, dtype=np.int8)
    f = cov.ravel()
    y[f >= POS_T] = 1
    y[f <= NEG_T] = 0
    return y


def load_pack(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    out = {}
    for ds in meta:
        names = z[f"{ds}|names"]
        inst = [[] for _ in names]
        for t, m in zip(z[f"{ds}|inst_tile"], z[f"{ds}|inst_mask"]):
            inst[t].append(m.astype(bool))
        splits = {}
        for key, m in meta[ds].items():
            splits[key] = {"train": z[f"{ds}|{key}|train"], "test": z[f"{ds}|{key}|test"],
                           "prob": z[f"{ds}|{key}|prob"], "threshold": m["threshold"]}
        out[ds] = {"names": [str(n) for n in names], "src": [str(s) for s in z[f"{ds}|src"]],
                   "cov": z[f"{ds}|cov"], "inst": inst, "splits": splits}
    return out


def maps_from_records(records):
    """evaluate._infer records -> {tile name: (prob 28x28, own gt 28x28)}."""
    return {r["name"]: (np.asarray(r["prob"], np.float64), np.asarray(r["gt"], bool))
            for r in records}


def _align(S, idx, maps, what):
    names = [S["names"][j] for j in idx]
    miss = [n for n in names if n not in maps]
    if miss or len(maps) != len(names):
        raise SystemExit(f"{what}: probe has {len(names)} tiles, YOLO {len(maps)}, "
                         f"{len(miss)} probe tiles missing, so the runs are not paired")
    return [maps[n][0] for n in names], [maps[n][1] for n in names]


def _score(S, te, probs, thr, rule, own_gt=None):
    ys, ps, tl = [], [], []
    for n, (j, prob) in enumerate(zip(te, probs)):
        cov = S["cov"][j]
        prob = np.asarray(prob, np.float64).reshape(cov.shape)
        if rule == "probe":
            y = ternary(cov); k = y >= 0; gt = cov >= 0.5
            ys.append(y[k]); ps.append(prob.ravel()[k])
        else:
            gt = own_gt[n]
            ys.append(gt.ravel().astype(np.int8)); ps.append(prob.ravel())
        tl.append({"prob": prob, "gt": gt, "gt_instances": S["inst"][j]})
    Y, P = np.concatenate(ys), np.concatenate(ps)
    pm = pe.patch_metrics(Y, P, thr)
    mm = pe.mask_metrics(tl, thr)
    im = pe.instance_map(tl, thr, min_size=8, smooth=1)
    return {"patch_ap": pm["ap"], "auc": pm["auc"], "precision": pm.get("precision"),
            "recall": pm.get("recall"), "f1": pm["f1"], "mask_iou": mm["mean_iou"],
            "dice": mm["mean_dice"], "component_ap50": im["AP_50"], "component_ap75": im["AP_75"],
            "component_map": im["mAP_50_95"], "n_pred": im["n_pred_instances"],
            "n_gt": im["n_gt_instances"], "threshold": float(thr), "cells": int(len(Y))}


def _frames(S, te, probs, thr, rule, own_gt=None):
    fr = {}
    for n, (j, prob) in enumerate(zip(te, probs)):
        cov = S["cov"][j]
        prob = np.asarray(prob, np.float64).reshape(cov.shape)
        if rule == "probe":
            y = ternary(cov); k = y >= 0; gt = cov >= 0.5
        else:
            gt = own_gt[n]; y = gt.ravel().astype(np.int8); k = np.ones_like(y, bool)
        pred = prob >= thr
        inter, union = float((pred & gt).sum()), float((pred | gt).sum())
        d = fr.setdefault(S["src"][j], {"y": [], "p": [], "iou": []})
        d["y"].append(y[k]); d["p"].append(prob.ravel()[k])
        if union > 0:
            d["iou"].append(inter / union)
    return {f: {"y": np.concatenate(v["y"]), "p": np.concatenate(v["p"]), "iou": v["iou"]}
            for f, v in fr.items()}


def _stat(fr, keys):
    y = np.concatenate([fr[k]["y"] for k in keys]); p = np.concatenate([fr[k]["p"] for k in keys])
    ious = [i for k in keys for i in fr[k]["iou"]]
    ap = average_precision_score(y, p) if 0 < y.sum() < len(y) else np.nan
    return ap, (np.mean(ious) if ious else np.nan)


def rescore(S, key, train_maps, test_maps):
    """One paired run. Returns (metrics by rule, frame tables for the bootstrap)."""
    sp = S["splits"][key]
    tr, te = sp["train"], sp["test"]
    ytr, gtr = _align(S, tr, train_maps, f"{key} train")
    yte, gte = _align(S, te, test_maps, f"{key} test")
    thr0, _ = pe.best_f1_threshold(np.concatenate([g.ravel() for g in gtr]).astype(np.int8),
                                   np.concatenate([p.ravel() for p in ytr]))
    Yk, Pk = [], []
    for j, p in zip(tr, ytr):
        y = ternary(S["cov"][j]); k = y >= 0
        Yk.append(y[k]); Pk.append(p.ravel()[k])
    thr2, _ = pe.best_f1_threshold(np.concatenate(Yk), np.concatenate(Pk))
    probe = list(sp["prob"])
    m = {"R0 as reported": _score(S, te, yte, thr0, "all", gte),
         "R2 probe rule": _score(S, te, yte, thr2, "probe"),
         "probe": _score(S, te, probe, sp["threshold"], "probe")}
    fr = {"yolo_R0": _frames(S, te, yte, thr0, "all", gte),
          "yolo_R2": _frames(S, te, yte, thr2, "probe"),
          "probe": _frames(S, te, probe, sp["threshold"], "probe")}
    return m, fr


def _ci(a):
    return [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]


def bootstrap(frames, held_out=(), draws=2000, seed=0):
    """frames: {label: frame tables from rescore}. held_out: labels averaged per draw."""
    rng = np.random.default_rng(seed)
    models = ("yolo_R0", "yolo_R2", "probe")
    d = {k: {m: [] for m in models} for k in frames}
    for _ in range(draws):
        for k, fr in frames.items():
            f = list(fr["probe"])
            pick = [f[i] for i in rng.integers(0, len(f), len(f))]
            for m in models:
                d[k][m].append(_stat(fr[m], pick))
    out = {}

    def entry(arrs, pts):
        e = {}
        for m in models:
            e[m] = {"patch_ap": {"point": float(pts[m][0]), "ci95": _ci(arrs[m][:, 0])},
                    "mask_iou": {"point": float(pts[m][1]), "ci95": _ci(arrs[m][:, 1])}}
        for m in ("yolo_R2", "yolo_R0"):
            da = arrs["probe"] - arrs[m]
            e[f"probe_minus_{m}"] = {
                "patch_ap": {"point": float(pts["probe"][0] - pts[m][0]), "ci95": _ci(da[:, 0]),
                             "share_draws_le_0": float(np.mean(da[:, 0] <= 0))},
                "mask_iou": {"point": float(pts["probe"][1] - pts[m][1]), "ci95": _ci(da[:, 1]),
                             "share_draws_le_0": float(np.mean(da[:, 1] <= 0))}}
        return e

    for k, fr in frames.items():
        arrs = {m: np.array(d[k][m]) for m in models}
        pts = {m: _stat(fr[m], list(fr[m])) for m in models}
        out[k] = {"frames": len(fr["probe"]), **entry(arrs, pts)}
    if held_out:
        arrs = {m: np.mean([np.array(d[k][m]) for k in held_out], axis=0) for m in models}
        pts = {m: np.mean([_stat(frames[k][m], list(frames[k][m])) for k in held_out], axis=0)
               for m in models}
        out["held-out mean"] = entry(arrs, pts)
    return out
