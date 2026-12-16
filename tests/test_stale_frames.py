"""每段開始前丟掉相機緩衝裡的舊影格（2026-12-10）。

實機 411409 的 tilt-left-2 第一張快照拍到右傾：操作者按 Enter、填量角器的
那段時間沒有人讀相機，驅動留著上一段結束時的 4 張畫面，錄製一開始就先讀到它們。
"""
from __future__ import annotations

import pytest

from geometry.measurement_log import metadata_lines
from geometry.rating_alarm import _read_rows as alarm_rows
from geometry.rating_pack import find_items
from geometry.recording import Recording, snapshot_name
from geometry.session_analysis import STALE_LEAD_FRAMES, analyse_session, read_rows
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


# ---- 修正之前錄的舊資料（2026-12-10）-------------------------------------

def _csv(folder, *, header=("# captured_at=2026-12-01T10:00:00",), frames=10,
         rejected=(), shots=(), name="tilt-left-1"):
    """一段逐幀 CSV。前 4 幀的 θ_sym 是上一段的 −14°，之後是這一段的 +25°。"""
    folder.mkdir(parents=True, exist_ok=True)
    lines = list(header) + ["# subject=S01", "# condition=tilt-left",
                            "frame,elapsed_s,usable,reject_reason,theta_sym_deg"]
    for i in range(1, frames + 1):
        sym = -14.0 if i <= 4 else 25.0
        if i in rejected:
            lines.append(f"{i},{i * 0.2:.1f},0,垂直視差太大,{sym}")
        else:
            lines.append(f"{i},{i * 0.2:.1f},1,,{sym}")
    path = folder / f"{name}.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for frame in shots:
        for sub in ("", "raw"):
            shot = folder / f"{name}-shots" / sub / snapshot_name(frame, frame * 0.2, 1.0, "正常")
            shot.parent.mkdir(parents=True, exist_ok=True)
            shot.write_bytes(b"png")
    return path


def test_new_csvs_say_the_stale_frames_were_dropped():
    assert "# stale_frames_dropped=1" in metadata_lines(subject="S01")


def test_an_old_csv_loses_its_first_four_frames(tmp_path):
    rows, _ = read_rows(_csv(tmp_path))
    assert [r["frame"] for r in rows] == [str(i) for i in range(5, 11)]
    assert {r["theta_sym_deg"] for r in rows} == {"25.0"}, "上一段的姿勢不能留在這一段"


def test_the_cut_follows_the_frame_number_not_the_row_count(tmp_path):
    """被略過的幀也有一列，所以照 frame 欄切；第 2 幀被略過也一樣只切到第 4 幀。"""
    rows, _ = read_rows(_csv(tmp_path, rejected=(2,)))
    assert rows[0]["frame"] == str(STALE_LEAD_FRAMES + 1)


def test_a_csv_recorded_after_the_fix_is_kept_whole(tmp_path):
    header = ("# captured_at=2026-12-11T10:00:00", "# stale_frames_dropped=1")
    rows, _ = read_rows(_csv(tmp_path, header=header))
    assert len(rows) == 10


def test_a_csv_without_the_recorder_header_is_left_alone(tmp_path):
    """沒有 captured_at 就不是量測程式錄的，不知道開頭是什麼，不動。"""
    rows, _ = read_rows(_csv(tmp_path, header=()))
    assert len(rows) == 10


def test_a_segment_with_only_stale_frames_says_so(tmp_path):
    with pytest.raises(ValueError, match="舊影格"):
        read_rows(_csv(tmp_path, frames=4))


def test_the_analysis_counts_only_this_segments_frames(tmp_path):
    summary = analyse_session(_csv(tmp_path, rejected=(1, 2, 3)))
    assert summary.frames == 6
    assert summary.usable == 6, "前 3 幀的略過屬於緩衝裡的舊畫面，不算這一段的略過率"


def test_the_rating_alarm_reads_the_same_rows(tmp_path):
    assert [r["frame"] for r in alarm_rows(_csv(tmp_path))[0]][0] == "5"


def test_packs_leave_out_the_first_snapshot_of_an_old_segment(tmp_path):
    _csv(tmp_path / "S01", shots=(1, 51, 102))
    items, _, _ = find_items([tmp_path])
    assert sorted(int(i.frame) for i in items) == [51, 102]


def test_packs_keep_the_first_snapshot_after_the_fix(tmp_path):
    header = ("# captured_at=2026-12-11T10:00:00", "# stale_frames_dropped=1")
    _csv(tmp_path / "S01", header=header, shots=(1, 51, 102))
    items, _, _ = find_items([tmp_path])
    assert sorted(int(i.frame) for i in items) == [1, 51, 102]
