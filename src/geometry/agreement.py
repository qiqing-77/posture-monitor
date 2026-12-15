"""兩種量法的一致界限（Bland–Altman），同一位受試者可以有好幾筆。

## 為什麼不直接取差值的標準差

一致界限是「平均差 ± 1.96 × 單一筆差值的標準差」，回答的是：換一個人、換一段，
兩種量法大概會差在哪個範圍。同一個人的幾筆差值彼此相近（都帶著這個人自己的偏差），
直接取標準差會把它們當成獨立的觀測，受試者之間的散佈被低估，界限就畫得太窄。

所以這裡把差值拆成兩層：受試者之間（每個人自己的平均偏差各不相同）與受試者之內
（同一個人每一筆之間的跳動），用單因子隨機效果 ANOVA 估兩層的變異數，相加才是
「隨便抽一個人的一筆」差值的變異數。這是 Bland & Altman 2007（J Biopharm Stat
17:571–582，同一人多筆、真值會變的情況）處理同一人多筆資料的做法。每人恰好一筆時，
結果與一般的樣本標準差相同。

模型：d_ij = μ + b_i + e_ij，Var(b) = σ_b²、Var(e) = σ_w²。
- MS_w = Σ(d_ij − d̄_i)² / (N − k)，期望值 σ_w²
- MS_b = Σ m_i (d̄_i − d̄)² / (k − 1)，期望值 σ_w² + n0 σ_b²，
  n0 = (N − Σm_i² / N) / (k − 1)
- σ_b² = max(0, (MS_b − MS_w) / n0)，單一筆差值的變異數 = σ_b² + σ_w²

平均差取全部筆數的平均。

## 信賴區間

17 個人估出來的界限本身也不準，所以附上界限兩端的 95% 區間：以受試者為單位重抽
（同一人被抽到兩次時當成兩個人），百分位法。人太少時不給。

這個模組只做數字，不排版。
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

Z = 1.96
# 受試者少於這個數時不給界限的信賴區間：以受試者為單位重抽，人太少沒有意義。
MIN_SUBJECTS_FOR_INTERVAL = 5
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261215


@dataclass(frozen=True)
class Agreement:
    n: int                      # 筆數
    subjects: int
    bias: float                 # 平均差
    sd: float | None            # 單一筆差值的標準差（受試者間與受試者內合計）
    between_sd: float | None    # 受試者之間（每人平均偏差的散佈）；算不出來是 None
    within_sd: float | None     # 受試者之內；每人只有一筆時是 None
    lower_interval: tuple[float, float] | None = None
    upper_interval: tuple[float, float] | None = None

    @property
    def limits(self) -> tuple[float, float] | None:
        if self.sd is None:
            return None
        return self.bias - Z * self.sd, self.bias + Z * self.sd


def _components(values: np.ndarray, labels: list[str]):
    """回傳 (平均差, 單筆標準差, 受試者間標準差, 受試者內標準差)。"""
    groups: dict[str, list[float]] = {}
    for value, label in zip(values.tolist(), labels):
        groups.setdefault(label, []).append(value)
    n = values.size
    k = len(groups)
    bias = float(values.mean())
    if n < 2:
        return bias, None, None, None
    means = {g: float(np.mean(v)) for g, v in groups.items()}
    ss_within = sum(sum((x - means[g]) ** 2 for x in v) for g, v in groups.items())
    ss_between = sum(len(v) * (means[g] - bias) ** 2 for g, v in groups.items())
    ms_within = ss_within / (n - k) if n > k else None
    ms_between = ss_between / (k - 1) if k > 1 else None
    if ms_within is None:            # 每人一筆：就是一般的樣本變異數
        return bias, math.sqrt(ms_between), math.sqrt(ms_between), None
    if ms_between is None:           # 只有一個人
        return bias, math.sqrt(ms_within), None, math.sqrt(ms_within)
    n0 = (n - sum(len(v) ** 2 for v in groups.values()) / n) / (k - 1)
    var_between = max(0.0, (ms_between - ms_within) / n0)
    total = var_between + ms_within
    return bias, math.sqrt(total), math.sqrt(var_between), math.sqrt(ms_within)


def _interval(values: list[float], reps: int) -> tuple[float, float] | None:
    if len(values) < reps * 0.5:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def limits_of_agreement(differences, subjects: list[str],
                        reps: int = BOOTSTRAP_REPS) -> Agreement | None:
    """differences[i] 是第 i 筆的「方法甲 − 方法乙」，subjects[i] 是它屬於哪位受試者。

    NaN 的筆數直接略過。一筆都沒有時回傳 None。
    """
    values = np.asarray(differences, dtype=float)
    if values.size != len(subjects):
        raise ValueError("差值與受試者的筆數不一樣")
    keep = np.isfinite(values)
    values = values[keep]
    labels = [s for s, k in zip(subjects, keep.tolist()) if k]
    if values.size == 0:
        return None
    bias, sd, between, within = _components(values, labels)
    names = sorted(set(labels))
    lower = upper = None
    if sd is not None and len(names) >= MIN_SUBJECTS_FOR_INTERVAL:
        by_subject = {name: [] for name in names}
        for value, label in zip(values.tolist(), labels):
            by_subject[label].append(value)
        rng = random.Random(BOOTSTRAP_SEED)
        lows, highs = [], []
        for _ in range(reps):
            sample, sample_labels = [], []
            for index in range(len(names)):
                drawn = by_subject[rng.choice(names)]
                sample.extend(drawn)
                sample_labels.extend([str(index)] * len(drawn))   # 抽到兩次算兩個人
            b, s, _, _ = _components(np.array(sample), sample_labels)
            if s is not None and math.isfinite(s):
                lows.append(b - Z * s)
                highs.append(b + Z * s)
        lower, upper = _interval(lows, reps), _interval(highs, reps)
    return Agreement(int(values.size), len(names), bias, sd, between, within, lower, upper)
