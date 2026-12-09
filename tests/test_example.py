"""Проверка ручных вычислений иллюстративного примера (этап 11)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))
import ordinalcluster as oc  # noqa: E402
from illustrative_example import build  # noqa: E402


@pytest.fixture(scope="module")
def ex():
    d = build()
    return d.counts()


def test_multisets_by_hand(ex):
    K, _ = ex
    # P1: К1 = (Н,С,В) = (0,0,3), К2 = (0,1,2), К3 = (0,1,2)
    assert K[0].tolist() == [0, 0, 3, 0, 1, 2, 0, 1, 2]
    assert K[2].tolist() == [0, 3, 0, 0, 3, 0, 1, 2, 0]


def test_d11_by_hand(ex):
    K, bl = ex
    D = oc.pairwise_distances(K, "d11", bl)
    assert D[0, 2] == 6 + 4 + 4 == 14   # P1–P3
    assert D[0, 3] == 6 + 4 + 6 == 16   # P1–P4


def test_w1_by_hand(ex):
    K, bl = ex
    D = oc.pairwise_distances(K, "wasserstein", bl)
    assert D[0, 2] == pytest.approx((1 / 2 + (2 / 3) / 2 + 1 / 2) / 3)  # 0.444
    # P1–P4: К1 (2/3+1)/2=5/6, К2 (2/3+2/3)/2=2/3, К3 (1+2/3)/2=5/6 -> 7/9
    assert D[0, 3] == pytest.approx((5 / 6 + 2 / 3 + 5 / 6) / 3)


def test_cluster_merge_p3(ex):
    K, bl = ex
    m = oc.MultisetAgglomerative("d11", "aggregate", "sum").fit(K, bl)
    # d11(P3, P1+P2) = 7 + 5 + 5 = 17 < d11(P3, P4+P5) = 19
    assert m.steps_[2].distance == 17
    lab = oc.MultisetAgglomerative("wasserstein", "average", tie_break="lexicographic").fit(K, bl).labels_at(2)
    assert lab[2] == lab[3] == lab[4] != lab[0]


def test_maska_vs_exceeds_one(ex):
    """V_s > 1: d(R_a, R_b) не является верхней границей d(Q_sa*, Q_sb*)."""
    K, bl = ex
    d = build()
    m = oc.MASKA("d11").fit(K, bl, d.vote_counts()[:, ::-1], La=[0])
    assert m.d_star_ == 9 and max(sp.V for sp in m.splits_) == pytest.approx(11 / 9)
