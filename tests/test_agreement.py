"""一致界限：同一人多筆時，受試者之間的散佈不能被當成獨立觀測稀釋掉。"""
import numpy as np
import pytest

from src.geometry.agreement import limits_of_agreement


def test_one_row_per_subject_equals_plain_sample_sd():
    diffs = [1.0, -2.0, 3.5, 0.5, -1.0, 2.0]
    a = limits_of_agreement(diffs, [f"S{i}" for i in range(6)], reps=200)
    assert a.bias == pytest.approx(np.mean(diffs))
    assert a.sd == pytest.approx(np.std(diffs, ddof=1))
    assert a.within_sd is None
    assert a.limits == pytest.approx((a.bias - 1.96 * a.sd, a.bias + 1.96 * a.sd))


def test_single_subject_uses_within_spread():
    a = limits_of_agreement([1.0, 2.0, 3.0], ["S1"] * 3)
    assert a.sd == pytest.approx(1.0)
    assert a.between_sd is None and a.lower_interval is None


def test_balanced_design_matches_anova_by_hand():
    # 3 人各 2 筆。MS_w = 0.5（每人兩筆差 1），每人平均 0、2、4 → MS_b = 2 × 4 = 8，
    # n0 = 2，σ_b² = (8 − 0.5) / 2 = 3.75，單筆變異數 = 4.25。
    diffs = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    a = limits_of_agreement(diffs, ["A", "A", "B", "B", "C", "C"])
    assert a.bias == pytest.approx(2.0)
    assert a.within_sd == pytest.approx(np.sqrt(0.5))
    assert a.between_sd == pytest.approx(np.sqrt(3.75))
    assert a.sd == pytest.approx(np.sqrt(4.25))


def test_clustered_data_gives_wider_limits_than_naive_sd():
    # 每人自己的偏差差很多、同一人內幾乎不動，而且每人筆數不同：
    # 直接取標準差會被筆數多的人主導，低估「換一個人」的散佈。
    rng = np.random.default_rng(0)
    diffs, subjects = [], []
    for i, offset in enumerate([-6.0, -3.0, 0.0, 3.0, 6.0, 1.0]):
        count = 20 if i == 2 else 2
        diffs += (offset + rng.normal(0, 0.2, count)).tolist()
        subjects += [f"S{i}"] * count
    a = limits_of_agreement(diffs, subjects, reps=300)
    assert a.sd > np.std(diffs, ddof=1) * 1.3
    assert a.between_sd > a.within_sd * 10


def test_negative_between_variance_is_clamped_to_zero():
    # 每人平均完全一樣：受試者之間沒有散佈，σ_b² 不能是負的。
    a = limits_of_agreement([-1.0, 1.0, -1.0, 1.0], ["A", "A", "B", "B"])
    assert a.between_sd == 0.0
    assert a.sd == pytest.approx(a.within_sd)


def test_nan_rows_skipped_and_empty_is_none():
    a = limits_of_agreement([1.0, float("nan"), 3.0], ["A", "B", "C"])
    assert a.n == 2 and a.subjects == 2
    assert limits_of_agreement([float("nan")], ["A"]) is None


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        limits_of_agreement([1.0, 2.0], ["A"])


def test_interval_needs_five_subjects_and_brackets_the_limits():
    rng = np.random.default_rng(1)
    subjects = [f"S{i}" for i in range(8) for _ in range(3)]
    diffs = rng.normal(1.0, 2.0, len(subjects))
    a = limits_of_agreement(diffs, subjects, reps=400)
    low, high = a.limits
    assert a.lower_interval[0] < low < a.lower_interval[1]
    assert a.upper_interval[0] < high < a.upper_interval[1]
    few = limits_of_agreement(diffs[:12], subjects[:12], reps=400)
    assert few.subjects == 4 and few.lower_interval is None


def test_interval_is_reproducible():
    subjects = [f"S{i}" for i in range(6) for _ in range(2)]
    diffs = np.linspace(-3, 3, 12)
    a = limits_of_agreement(diffs, subjects, reps=200)
    b = limits_of_agreement(diffs, subjects, reps=200)
    assert a.lower_interval == b.lower_interval
