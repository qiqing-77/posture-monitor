"""每段開始前丟掉相機緩衝裡的舊影格（2026-12-10）。

實機 411409 的 tilt-left-2 第一張快照拍到右傾：操作者按 Enter、填量角器的
那段時間沒有人讀相機，驅動留著上一段結束時的 4 張畫面，錄製一開始就先讀到它們。
"""
from __future__ import annotations

import pytest

from geometry.recording import Recording
from test_run_plan import PLAN, _plan_args, posture


class _BufferedCap:
    """前面排著幾張舊影格的相機。grab 與 read 都從同一個佇列拿。"""

    def __init__(self, stale: int, fresh: int = 50):
        self.queue = ["舊"] * stale + ["新"] * fresh
        self.grabs = 0

    def grab(self):
        if not self.queue:
            return False
        self.grabs += 1
        self.queue.pop(0)
        return True

    def read(self):
        return self.queue.pop(0)


def test_the_default_covers_the_four_buffers_seen_on_the_jetson():
    assert posture.STALE_FRAMES > 4


def test_dropping_reaches_past_every_stale_frame():
    cap = _BufferedCap(stale=4)
    posture._drop_stale_frames(cap)
    assert cap.read() == "新"


def test_dropping_stops_when_the_camera_stops_giving_frames():
    cap = _BufferedCap(stale=2, fresh=0)
    posture._drop_stale_frames(cap, count=5)
    assert cap.grabs == 2, "讀不到就停，掉線交給錄製迴圈處理"


def test_a_segment_starts_on_a_fresh_frame(tmp_path, monkeypatch):
    seen = []

    def measure(engine, calib, cap, args):
        seen.append(cap.read())
        raise KeyboardInterrupt

    monkeypatch.setattr(posture, "_measure_once", measure)
    monkeypatch.setattr(posture, "_make_judge", lambda *a: None)
    cap = _BufferedCap(stale=4)
    recording = posture._record(None, None, cap, _plan_args(tmp_path, PLAN),
                                None, None, None, 60.0)
    assert isinstance(recording, Recording)
    assert seen == ["新"], "第一幀是上一段留下的畫面，第一張快照會拍到上一個姿勢"


def test_the_baseline_starts_on_a_fresh_frame(tmp_path, monkeypatch):
    seen = []

    def measure(engine, calib, cap, args):
        seen.append(cap.read())
        raise KeyboardInterrupt

    monkeypatch.setattr(posture, "_measure_once", measure)
    cap = _BufferedCap(stale=4)
    with pytest.raises(KeyboardInterrupt):
        posture._collect_baseline(None, None, cap, _plan_args(tmp_path, PLAN), 30.0)
    assert seen == ["新"]
