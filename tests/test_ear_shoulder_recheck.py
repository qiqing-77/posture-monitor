"""分析舊 CSV 時重算耳肩距（2026-12-16）。

錄製端從 `5310b3c` 起擋耳肩距不合理的幀（背景另一個人的點被接成耳與肩），
但之前錄的 CSV 只記了當時的 usable。分析時用 CSV 的像素座標與標定檔重算，
超出 `pipeline._PLAUSIBLE_EAR_SHOULDER_MM` 的改成略過。
"""
import numpy as np
import pytest

import posture
from calibration.stereo_calibration import StereoCalibrationResult
from geometry import pipeline, session_analysis
from geometry.cohort import collect
from geometry.session_analysis import (EAR_SHOULDER_RECHECK, analyse_session,
                                       ear_shoulder_note, read_rows,
                                       recheck_ear_shoulder)
from geometry_synthetic import make_synthetic_stereo_calibration, project_point

K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
BASELINE_MM = 60.0
CALIB = make_synthetic_stereo_calibration(K, BASELINE_MM)
_RIGHT_EYE_T = np.array([-BASELINE_MM, 0.0, 0.0])
_POINTS = ("right_ear", "right_shoulder", "left_shoulder", "left_ear")
_PIXEL_COLUMNS = [f"{name}_{eye}{axis}_px"
                  for name in _POINTS for eye in ("l", "r") for axis in ("x", "y")]
_HEADER = ",".join(["frame", "elapsed_s", "usable", "reject_reason",
                    "theta_ca_deg", "theta_sym_deg"] + _PIXEL_COLUMNS)

# 相機前 650mm 坐著的人（左相機座標，y 往下）。
SHOULDER_R = np.array([-60.0, 80.0, 650.0])
SHOULDER_L = np.array([120.0, 80.0, 700.0])


def _pixels(point):
    left = project_point(K, np.eye(3), np.zeros(3), point)
    right = project_point(K, np.eye(3), _RIGHT_EYE_T, point)
    return [*left, *right]


def _row(frame, ear_r=None, ear_l=None, shoulder_r=SHOULDER_R, shoulder_l=SHOULDER_L,
         usable=1, reason="", ca=8.0, drop=()):
    """一列。缺的點留空；drop 給 (點名, 眼) 讓那一眼看不到那個點。"""
    points = {"right_ear": ear_r, "right_shoulder": shoulder_r,
              "left_shoulder": shoulder_l, "left_ear": ear_l}
    cells = []
    for name in _POINTS:
        point = points[name]
        values = [""] * 4 if point is None else [f"{v:.2f}" for v in _pixels(point)]
        if (name, "l") in drop:
            values[0:2] = ["", ""]
        if (name, "r") in drop:
            values[2:4] = ["", ""]
        cells += values
    return ",".join([str(frame), f"{frame * 0.2:.1f}", str(usable), reason,
                     "" if ca is None else str(ca), "1.0"] + cells)


def _ear_above(shoulder, length):
    return shoulder + np.array([0.0, -length, 0.0])


def _write(tmp_path, rows, name="upright-1.csv", header=_HEADER):
    path = tmp_path / name
    path.write_text("\n".join(["# subject=P01", "# condition=upright", header] + rows) + "\n",
                    encoding="utf-8")
    return path


def test_the_threshold_is_the_one_the_recording_uses():
    """門檻只有一份：分析與錄製用同一個物件，不是抄一份數字。"""
    assert session_analysis._PLAUSIBLE_EAR_SHOULDER_MM is pipeline._PLAUSIBLE_EAR_SHOULDER_MM


def test_a_plausible_frame_stays_usable_and_an_impossible_one_is_skipped(tmp_path):
    rows = [_row(1, ear_r=_ear_above(SHOULDER_R, 170.0), ca=8.0),
            # 背景另一個人的點被接成右耳：與右肩差 500mm，θ_CA 92°。
            _row(2, ear_r=SHOULDER_R + np.array([500.0, 0.0, 0.0]), ca=92.0),
            _row(3, ear_r=_ear_above(SHOULDER_R, 200.0), ca=10.0)]
    summary = analyse_session(_write(tmp_path, rows), calibration=CALIB)

    assert summary.usable == 2
    assert summary.ear_shoulder.rejected == 1
    key, = summary.reasons
    assert EAR_SHOULDER_RECHECK in summary.reason_examples[key]
    assert "500mm" in summary.reason_examples[key]
    # 92° 那一幀不進平均。
    assert summary.angle("θ_CA").mean == pytest.approx(9.0)


def test_too_short_is_skipped_too(tmp_path):
    rows = [_row(1, ear_r=_ear_above(SHOULDER_R, 40.0)),
            _row(2, ear_r=_ear_above(SHOULDER_R, 170.0))]
    summary = analyse_session(_write(tmp_path, rows), calibration=CALIB)
    assert summary.usable == 1


def test_without_a_calibration_the_csv_is_trusted_as_before(tmp_path):
    rows = [_row(1, ear_r=SHOULDER_R + np.array([500.0, 0.0, 0.0]), ca=92.0)]
    summary = analyse_session(_write(tmp_path, rows))
    assert summary.usable == 1
    assert summary.ear_shoulder is None


def test_the_left_side_is_checked_when_the_right_pair_is_incomplete(tmp_path):
    """與 `theta_ca_on_available_side` 同一個選法：右耳右肩不齊就看左側。"""
    far = SHOULDER_L + np.array([0.0, 0.0, 500.0])
    rows = [
        # 右耳只有左眼看得到：θ_CA 當時用左側，左側耳肩距 500mm。
        _row(1, ear_r=_ear_above(SHOULDER_R, 170.0), ear_l=far,
             drop=[("right_ear", "r")]),
        # 右側齊全且合理：用右側，左側那個離譜的左耳不管。
        _row(2, ear_r=_ear_above(SHOULDER_R, 170.0), ear_l=far),
    ]
    path = _write(tmp_path, rows)
    rows_read, _ = read_rows(path)
    result = recheck_ear_shoulder(rows_read, CALIB)
    assert result.rejected == 1
    assert [r["usable"] for r in rows_read] == ["0", "1"]


def test_rows_already_skipped_keep_their_own_reason(tmp_path):
    rows = [_row(1, ear_r=SHOULDER_R + np.array([500.0, 0.0, 0.0]), usable=0,
                 reason="深度 54mm 不合理")]
    rows_read, _ = read_rows(_write(tmp_path, rows))
    assert recheck_ear_shoulder(rows_read, CALIB).rejected == 0
    assert rows_read[0]["reject_reason"] == "深度 54mm 不合理"


def test_old_files_without_pixel_columns_are_counted_as_unchecked(tmp_path):
    """2026-11-17 以前的檔沒有像素欄，重算不了，要讓人知道沒檢查到。"""
    header = "frame,elapsed_s,usable,reject_reason,theta_ca_deg,theta_sym_deg"
    rows = ["1,0.2,1,,8.0,1.0", "2,0.4,1,,,1.0"]  # 第二幀沒有 θ_CA，錄製端也不檢查
    summary = analyse_session(_write(tmp_path, rows, header=header), calibration=CALIB)
    assert summary.usable == 2
    assert summary.ear_shoulder.unchecked == 1
    assert "1 個有 θ_CA 的可用幀缺耳、肩像素欄" in ear_shoulder_note([summary])


def test_cohort_passes_the_calibration_through(tmp_path):
    rows = [_row(1, ear_r=_ear_above(SHOULDER_R, 170.0)),
            _row(2, ear_r=SHOULDER_R + np.array([500.0, 0.0, 0.0]))]
    _write(tmp_path, rows)
    session, = collect([tmp_path], calibration=CALIB).sessions
    assert session.usable == 1
    assert "1 幀原本記成可用，改為略過" in ear_shoulder_note([session])


@pytest.mark.parametrize("mode", ["analyse", "cohort"])
def test_the_calibration_option_defaults_to_the_usual_file(mode):
    args = posture.build_parser().parse_args([mode, "x.csv"])
    assert str(args.calibration).replace("\\", "/") == "data/calibration_output/stereo.npz"


@pytest.mark.parametrize("mode", ["analyse", "cohort"])
def test_a_missing_calibration_is_said_out_loud(tmp_path, capsys, mode):
    rows = [_row(1, ear_r=SHOULDER_R + np.array([500.0, 0.0, 0.0]), ca=92.0)]
    path = _write(tmp_path, rows)
    args = posture.build_parser().parse_args(
        [mode, str(path), "--calibration", str(tmp_path / "nope.npz")])
    {"analyse": posture._run_analyse, "cohort": posture._run_cohort}[mode](args)
    out = capsys.readouterr().out
    assert "沒有套用耳肩距檢查" in out


@pytest.mark.parametrize("mode", ["analyse", "cohort"])
def test_a_good_calibration_prints_how_many_frames_were_skipped(tmp_path, capsys, mode):
    rows = [_row(1, ear_r=_ear_above(SHOULDER_R, 170.0)),
            _row(2, ear_r=SHOULDER_R + np.array([500.0, 0.0, 0.0]), ca=92.0)]
    path = _write(tmp_path, rows)
    calib_path = tmp_path / "stereo.npz"
    CALIB.save(calib_path)
    assert StereoCalibrationResult.load(calib_path).image_size == CALIB.image_size
    args = posture.build_parser().parse_args(
        [mode, str(path), "--calibration", str(calib_path)])
    {"analyse": posture._run_analyse, "cohort": posture._run_cohort}[mode](args)
    out = capsys.readouterr().out
    assert "1 幀原本記成可用，改為略過" in out
    assert "沒有套用" not in out


# ---- kinovea、ratings、profile-ref 也走同一套重算 ----------------------------

_MISPAIRED = SHOULDER_R + np.array([500.0, 0.0, 0.0])


def test_kinovea_does_not_compare_a_mispaired_frame(tmp_path):
    from types import SimpleNamespace

    from geometry.kinovea import EAR_SHOULDER_IMAGE, match_images
    path = _write(tmp_path, [_row(1, ear_r=_ear_above(SHOULDER_R, 170.0)),
                             _row(2, ear_r=_MISPAIRED, ca=92.0)], name="tilt-left-1.csv")
    annotated = SimpleNamespace(annotations=[SimpleNamespace(blind_id=b, angle=5.0)
                                             for b in ("a", "b")])
    key = {b: SimpleNamespace(segment_csv=str(path), subject="P01", segment="P01/tilt-left-1.csv",
                              condition="tilt-left", frame=str(f))
           for b, f in (("a", 1), ("b", 2))}
    before = {i.blind_id: i.reason for i in match_images(annotated, key)}
    after = {i.blind_id: i.reason for i in match_images(annotated, key, CALIB)}
    assert before == {"a": "", "b": ""}
    assert after == {"a": "", "b": EAR_SHOULDER_IMAGE}


def test_the_absolute_alarm_does_not_count_a_mispaired_frame(tmp_path):
    from geometry.rating_alarm import _read_rows, absolute_call
    path = _write(tmp_path, [_row(1, ear_r=_ear_above(SHOULDER_R, 170.0), ca=8.0),
                             _row(2, ear_r=_MISPAIRED, ca=92.0)])
    thresholds = {"theta_ca_deg": 10.0}
    rows, check = _read_rows(path)
    assert check is None
    assert absolute_call(rows, thresholds, 0.5).alarm is True      # 92° 那一幀算成超標
    rows, check = _read_rows(path, CALIB)
    assert check.rejected == 1
    call = absolute_call(rows, thresholds, 0.5)
    assert call.alarm is False and call.frames == 1


def test_profile_ref_leaves_a_mispaired_frame_out_of_the_stereo_mean(tmp_path):
    from geometry.profile_reference import stereo_segment
    rows = [_row(i, ear_r=_ear_above(SHOULDER_R, 170.0), ca=10.0) for i in range(1, 7)]
    rows.append(_row(7, ear_r=_MISPAIRED, ca=94.0))
    path = _write(tmp_path, rows)
    assert stereo_segment(path).mean_deg == pytest.approx(22.0)
    checked = stereo_segment(path, CALIB)
    assert checked.mean_deg == pytest.approx(10.0)
    assert checked.frames == 6 and checked.ear_shoulder.rejected == 1


@pytest.mark.parametrize("mode", ["ratings", "kinovea", "profile-ref"])
def test_the_other_readers_default_to_the_same_calibration(mode):
    argv = {"ratings": ["ratings", "--key", "k.csv", "--config", "c.json"],
            "kinovea": ["kinovea", "--key", "k.csv"],
            "profile-ref": ["profile-ref", "clip.mp4"]}[mode]
    args = posture.build_parser().parse_args(argv)
    assert str(args.calibration).replace("\\", "/") == "data/calibration_output/stereo.npz"


def test_ratings_says_when_the_check_was_not_applied(tmp_path, capsys):
    args = posture.build_parser().parse_args(
        ["ratings", "--key", str(tmp_path / "k.csv"), "--config", str(tmp_path / "c.json"),
         "--calibration", str(tmp_path / "nope.npz")])
    posture._run_ratings(args)
    assert "沒有套用耳肩距檢查" in capsys.readouterr().out
