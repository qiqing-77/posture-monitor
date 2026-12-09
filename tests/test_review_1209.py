"""2026-12-09 全面 review 找到的 bug 的回歸測試。

每一條都先確認在修之前會失敗。程式碼沒有相機、沒有視窗，量測用假的。
"""
from __future__ import annotations

import pytest

from geometry.baseline import BaselineCollector, PostureBaseline
from geometry.judgement import Posture
from geometry.monitor import Mode, MonitorState
from geometry.preflight import FrameProbe, probe_items
from monitor_fakes import baseline as _baseline
from monitor_fakes import measurement


# ---- monitor：沒有量測的幀也要進狀態機 ---------------------------------

def test_monitoring_forgets_the_average_when_nobody_is_detected():
    """沒偵測到人的幀先前不進狀態機，離座後移動平均永遠不過期。"""
    state = MonitorState("S1", baseline=_baseline(theta_ca_deg=0.0), window=3)
    for i in range(3):
        state.feed(measurement(theta_ca=25.0), float(i))
    assert state.ca_window.count == 3
    result = None
    for i in range(3):
        result = state.miss("左眼沒有偵測到人", 10.0 + i)
    assert state.ca_window.count == 0
    assert result.verdict.posture is Posture.UNKNOWN


def test_a_miss_before_the_window_is_stale_keeps_the_average():
    state = MonitorState("S1", baseline=_baseline(), window=5)
    for i in range(5):
        state.feed(measurement(theta_ca=5.0), float(i))
    state.miss("左眼沒有偵測到人", 10.0)
    assert state.ca_window.count == 5


def test_misses_while_collecting_count_toward_the_rejection_limit():
    """略過率的分母少了沒有量測的幀，REJECTION_LIMIT 就低估。"""
    state = MonitorState("S1", countdown_s=0.0, baseline_s=5.0)
    state.request_baseline(0.0)
    t = 0.0
    for _ in range(60):
        t += 0.05
        state.feed(measurement(), t)
    for _ in range(30):
        t += 0.05
        state.miss("左眼沒有偵測到人", t)
    result = state.feed(measurement(), 6.0)
    assert result.mode is Mode.WAITING
    assert state.baseline is None
    assert "略過" in result.notice


def test_the_baseline_ends_on_time_even_if_the_last_frames_are_misses():
    state = MonitorState("S1", countdown_s=0.0, baseline_s=3.0)
    state.request_baseline(0.0)
    t = 0.0
    for _ in range(50):
        t += 0.05
        state.feed(measurement(), t)
    result = state.miss("左眼沒有偵測到人", 3.5)
    assert result.mode is Mode.MONITORING
    assert result.baseline_changed and state.baseline is not None


def test_misses_outside_monitoring_do_not_crash():
    state = MonitorState("S1")
    assert state.miss("x", 0.0).mode is Mode.WAITING
    state.request_baseline(0.0)
    assert state.miss("x", 1.0).phase_remaining_s is not None


# ---- monitor：重取基準失敗不該停掉判定 ---------------------------------

def test_a_failed_rezero_keeps_monitoring_with_the_old_baseline():
    old = _baseline(theta_ca_deg=3.0)
    state = MonitorState("S1", countdown_s=0.0, baseline_s=1.0, baseline=old, window=3)
    for i in range(3):
        state.feed(measurement(theta_ca=25.0), float(i))
    state.request_baseline(10.0)
    state.feed(measurement(), 10.1)
    result = state.feed(measurement(), 12.0)       # 幀數不夠，取不到
    assert result.mode is Mode.MONITORING
    assert state.baseline is old
    assert "沿用原本的基準" in result.notice and "按 c" in result.notice
    # 歸零期間沒更新的移動平均是舊資料，要清掉
    assert state.ca_window.count == 0
    after = state.feed(measurement(theta_ca=25.0), 13.0)
    assert after.verdict is not None


def test_a_failed_first_zero_still_waits():
    state = MonitorState("S1", countdown_s=0.0, baseline_s=1.0)
    state.request_baseline(0.0)
    state.feed(measurement(), 0.1)
    assert state.feed(measurement(), 1.5).mode is Mode.WAITING


# ---- monitor：相機掉線結束碼 -------------------------------------------

def test_monitor_exits_nonzero_when_the_camera_is_lost(monkeypatch, capsys):
    from posture_loader import load_posture_module
    from calibration.device import CameraReadError
    from geometry import recording as rec
    from view.window import NO_DISPLAY

    posture = load_posture_module()

    class Cap:
        def release(self):
            pass

    monkeypatch.setattr(posture, "_prepare", lambda a: (None, None, Cap()))
    monkeypatch.setattr(posture, "_open_display", lambda a: NO_DISPLAY)
    monkeypatch.setattr(
        posture, "_measure_once",
        lambda *a, **k: (_ for _ in ()).throw(CameraReadError("讀取相機影格失敗")))
    real = rec.CameraRetry
    monkeypatch.setattr(posture, "CameraRetry", lambda index: real(index, pause_s=0))
    args = posture.build_parser().parse_args(["monitor", "--subject", "S1"])
    with pytest.raises(SystemExit) as stop:
        posture._run_monitor(args)
    assert stop.value.code == 1


# ---- preflight：垂直視差檢查要看得到被擋掉的幀 -------------------------

def test_preflight_catches_a_bumped_camera_even_though_those_frames_are_unusable():
    """垂直視差 > 8px 的幀本來就被 unusable_reason 擋掉，只看可用幀的話
    這一項永遠過，「相機可能被碰過」的建議永遠不出現。"""
    bad = FrameProbe(shared_count=15, angle_disparity_px=12.0, depth_mm=620.0,
                     unusable="left_shoulder 的垂直視差 12.0px，左右配對錯了")
    items = probe_items([bad] * 10)
    disparity = [i for i in items if i.label == "垂直視差"]
    assert disparity and not disparity[0].ok
    assert "相機可能被碰過" in disparity[0].advice


# ---- baseline ----------------------------------------------------------

def test_describe_survives_a_shoulder_height_without_a_spread():
    base = _baseline(shoulder_height_mm=-120.0, shoulder_height_std_mm=None)
    text = base.describe()
    assert "肩高" in text and "不判這一項" in text


def test_a_one_frame_baseline_does_not_crash():
    collector = BaselineCollector(minimum_frames=1)
    collector.add(measurement())
    result = collector.finish("S1", 1.0)
    assert isinstance(result, PostureBaseline)
    assert result.theta_ca_standard_error_deg == 0.0


# ---- CSV 的 nan 與短列 --------------------------------------------------

def test_nan_angles_are_written_as_blank_cells(tmp_path):
    """寫入端把 nan 原樣寫成 `nan`，讀的地方沒有一律擋。"""
    import csv
    from geometry.measurement_log import MeasurementLog

    log = MeasurementLog(tmp_path / "a.csv", subject="S1")
    log.write(measurement(theta_ca=float("nan")),
              corrected=(float("inf"), 1.0))
    log.close()
    lines = [line for line in (tmp_path / "a.csv").read_text(encoding="utf-8").splitlines()
             if not line.startswith("#")]
    row = next(csv.DictReader(lines))
    assert row["theta_ca_deg"] == ""
    assert row["theta_ca_corrected_deg"] == ""
    assert row["theta_sym_corrected_deg"] == "1.0"


def test_a_failed_header_does_not_leave_the_file_open(tmp_path, monkeypatch):
    from geometry import measurement_log as module

    def boom(*args, **kwargs):
        raise RuntimeError("標頭寫不出來")

    monkeypatch.setattr(module, "metadata_lines", boom)
    opened = []
    real_open = module.Path.open

    def spy(self, *a, **k):
        handle = real_open(self, *a, **k)
        opened.append(handle)
        return handle

    monkeypatch.setattr(module.Path, "open", spy)
    with pytest.raises(RuntimeError):
        module.MeasurementLog(tmp_path / "b.csv", subject="S1")
    assert opened and opened[0].closed


def test_the_absolute_alarm_ignores_nan_cells():
    from geometry.rating_alarm import absolute_call

    rows = [{"usable": "1", "theta_ca_deg": "nan"},
            {"usable": "1", "theta_ca_deg": "15.0"}]
    call = absolute_call(rows, {"theta_ca_deg": 10.0}, 0.5)
    assert call.frames == 1 and call.share == 1.0


def test_parse_number_is_the_one_reader_of_csv_numbers():
    from geometry.session_analysis import parse_number

    for text in (None, "", "  ", "nan", "inf", "-inf", "abc"):
        assert parse_number(text) is None, text
    assert parse_number("0") == 0.0 and parse_number(" 2.5 ") == 2.5


def test_a_truncated_last_row_does_not_stop_the_whole_cohort(tmp_path):
    """程序被砍掉時最後一列會缺欄位，csv.DictReader 補的是 None。"""
    from geometry.cohort import collect
    from test_session_analysis import _HEADER, _NEW_COLUMNS, _usable_row, _write

    rows = [_usable_row(i + 1, 4.0, extra=",5.0,正常") for i in range(40)]
    rows.append("41,8.200,1,,4.0")                 # 只寫到第五欄就斷了
    path = _write(tmp_path, rows, header=_HEADER + _NEW_COLUMNS)
    cohort = collect([path])
    assert len(cohort.sessions) == 1


def test_replayed_and_stored_judgements_count_transitions_the_same_way(tmp_path):
    """判定器從未知起步，第一次進入正常是一次變化。重播少算 1，
    同一段從兩條路徑讀出來差一。"""
    from geometry.session_analysis import analyse_session
    from test_session_analysis import _HEADER, _NEW_COLUMNS, _usable_row, _write

    ca = [_usable_row(i + 1, 1.0, extra=",5.0,") for i in range(8)]
    stored = [_usable_row(i + 1, 1.0, extra=",5.0," + ("未知" if i < 2 else "正常"))
              for i in range(8)]
    header = _HEADER + _NEW_COLUMNS
    replayed = analyse_session(_write(tmp_path, ca, header=header, name="r.csv"),
                               window=3).judgement
    read_back = analyse_session(_write(tmp_path, stored, header=header, name="w.csv"),
                                window=3).judgement
    assert replayed.replayed and not read_back.replayed
    assert replayed.transitions == read_back.transitions == 1


# ---- 提問與代號 ---------------------------------------------------------

def test_a_protractor_answer_of_nan_is_left_blank(monkeypatch, capsys):
    from posture_loader import load_posture_module

    posture = load_posture_module()
    for text in ("nan", "inf", "-inf"):
        monkeypatch.setattr("builtins.input", lambda *_: text)
        assert posture._ask_angle("量角器") is None
    monkeypatch.setattr("builtins.input", lambda *_: "-12.5")
    assert posture._ask_angle("量角器") == 12.5


@pytest.mark.parametrize("subject", ["../x", "..", ".", "", "   ", "a/b", "a\\b", "C:x"])
def test_subjects_that_escape_the_data_folder_are_refused(subject):
    from argparse import Namespace
    from posture_loader import load_posture_module

    posture = load_posture_module()
    with pytest.raises(SystemExit, match="資料夾名稱"):
        posture._check_subject_is_a_name(Namespace(subject=subject))


@pytest.mark.parametrize("subject", ["受試者", "S02", "b411348", " P01 "])
def test_ordinary_subject_names_still_work(subject):
    from argparse import Namespace
    from posture_loader import load_posture_module

    posture = load_posture_module()
    args = Namespace(subject=subject)
    posture._check_subject_is_a_name(args)
    assert args.subject == subject.strip()


def test_study_refuses_a_path_subject_before_touching_the_camera(tmp_path, monkeypatch):
    import sys
    from posture_loader import load_posture_module

    posture = load_posture_module()
    calibration = tmp_path / "stereo.npz"
    calibration.write_bytes(b"x")
    monkeypatch.setattr(posture, "_run_study",
                        lambda a: pytest.fail("不該往下跑"))
    monkeypatch.setattr(sys, "argv", ["posture.py", "study", "--subject", "../x",
                                      "--calibration", str(calibration)])
    with pytest.raises(SystemExit, match="資料夾名稱"):
        posture.main()