import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import metrics as M  # noqa: E402
from overlap import wilson  # noqa: E402


def test_miou_perfect_prediction():
    lab = np.array([[0, 0, 6], [6, 4, 4]])
    cm = M.confusion(lab, lab)
    assert M.miou(cm, np.array([0, 4, 6])) == 1.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    pics = []
    for _ in range(20):
        lab = rng.integers(0, 3, (16, 16))
        pred = np.where(rng.random((16, 16)) < 0.7, lab, rng.integers(0, 3, (16, 16)))
        pics.append(M.confusion(lab, pred))
    pics = np.stack(pics)
    classes = np.array([0, 1, 2])
    lo, hi = M.bootstrap_ci(pics, classes, n=300, seed=1)
    assert lo <= M.miou(pics.sum(0), classes) <= hi


def test_wilson_interval():
    lo, hi = wilson(30, 60)
    assert lo < 0.5 < hi
    lo, hi = wilson(0, 40)
    assert lo == 0.0 and 0.0 < hi < 0.12      # zero hits still gives a non-zero upper bound
