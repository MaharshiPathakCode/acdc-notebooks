"""Segmentation metrics: confusion matrix, IoU, bootstrap intervals, CD and rCD."""

import numpy as np

import config as C


def confusion(gt, pred, n=C.NUM_CLASSES):
    idx = gt.astype(np.int64) * n + pred.astype(np.int64)
    return np.bincount(idx.ravel(), minlength=n * n).reshape(n, n)


def iou(cm):
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def miou(cm, classes):
    return float(np.nanmean(iou(cm)[classes]))


def bootstrap_ci(per_image_cm, classes, n=C.BOOTSTRAP_RESAMPLES, seed=0):
    """95 % interval of mIoU, resampling images with replacement."""
    rng = np.random.default_rng(seed)
    k = len(per_image_cm)
    vals = [miou(per_image_cm[rng.integers(0, k, k)].sum(0), classes) for _ in range(n)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def cd_rcd(miou_model, miou_ref, clean_model, clean_ref):
    """Corruption Degradation and relative CD (Kamann & Rother, CVPR 2020), in %.

    miou_model, miou_ref: mIoU per severity level of the model and the reference model.
    """
    d_m = [1 - x for x in miou_model]
    d_r = [1 - x for x in miou_ref]
    cd = 100 * sum(d_m) / sum(d_r)
    rcd = 100 * sum(d - (1 - clean_model) for d in d_m) / sum(d - (1 - clean_ref) for d in d_r)
    return cd, rcd
