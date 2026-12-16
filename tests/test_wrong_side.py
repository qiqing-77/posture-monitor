"""側傾彎錯邊的當場檢查與中文段落名稱。"""
from geometry.run_plan import check_segment
from geometry.study import SegmentReview, condition_label


def _review(condition, sym):
    return SegmentReview(condition=condition, trial=1, theta_ca_deg=0.0, usable=100,
                         frames=100, rejection_rate=0.0, theta_sym_deg=sym)


def _ok(condition, sym):
    return check_segment(_review(condition, sym), first_upright_after_baseline=False).ok


def test_leaning_the_other_way_fails_the_check():
    assert not _ok("tilt-right", +6.4)
    assert not _ok("tilt-left", -7.5)


def test_the_expected_side_and_small_values_pass():
    assert _ok("tilt-right", -6.4)
    assert _ok("tilt-left", +7.5)
    assert _ok("tilt-left", -2.0)
    assert _ok("tilt-left", None)
    assert _ok("upright", -9.0)


def test_label_carries_side_and_angle():
    assert condition_label("tilt-right", 30.0) == "右傾 30°"
    assert condition_label("upright") == "端正坐"


def test_the_preview_instruction_names_the_side_and_angle():
    """有預覽視窗時，畫面上的指示也要寫明哪一邊、幾度，和終端機一致。"""
    import posture
    zh, en = posture._study_instruction(
        "tilt-right", label=condition_label("tilt-right", 30.0), target=30.0)
    assert "右傾 30°" in zh
    assert "tilt right 30 deg" in en


def test_the_operator_prompt_is_printed_even_with_a_preview(capsys):
    """終端機的段落標題給操作者看，不能因為開了預覽視窗就不印。"""
    import posture
    posture._prompt("── 第 2 段／共 3 段　右傾 30°　60 秒 ──", False,
                    instruction=("右傾", "tilt right"))
    assert "右傾 30°" in capsys.readouterr().out


# ---- 沒彎到（2026-12-16） ---------------------------------------------

def _check(condition, sym, measured):
    return check_segment(_review(condition, sym), first_upright_after_baseline=False,
                         measured_angle_deg=measured)


def test_barely_tilting_against_the_protractor_fails_the_check():
    """實機：量角器 20°，θ_sym 只有 −1.6°。方向檢查（−3° 才算錯邊）抓不到。"""
    result = _check("tilt-left", -1.6, 20.0)
    assert not result.ok and result.wrong_tilt
    assert "沒彎到" in result.problems[0]
    assert not _check("tilt-right", +1.0, 20.0).ok


def test_the_no_tilt_check_is_lenient():
    """θ_sym 量肩線、量角器量上身，本來就不相等。只要往該彎的方向有動就放過。

    實機 98 段裡比值 0.1～0.2 的有 4 段（量角器 20°、θ_sym 2～4°），不重量。
    """
    assert _check("tilt-left", +1.0, 20.0).ok
    assert _check("tilt-right", -0.5, 30.0).ok
    assert _check("tilt-left", +2.5, 10.0).ok


def test_not_moving_toward_the_side_at_all_is_no_tilt():
    """往該彎的方向 0 以下、又沒到彎錯邊的 −3°：實機有一段 −0.4°。"""
    assert _check("tilt-left", -0.4, 15.0).wrong_tilt
    assert _check("tilt-left", 0.0, 20.0).wrong_tilt
    assert _check("tilt-right", +2.2, 15.0).wrong_tilt


def test_no_protractor_or_a_tiny_angle_skips_the_no_tilt_check():
    assert _check("tilt-left", 0.0, None).ok
    assert _check("tilt-left", 0.0, 4.0).ok


def test_the_wrong_side_is_flagged_for_the_extra_redo():
    result = _check("tilt-left", -13.9, 15.0)
    assert result.wrong_tilt and "彎錯邊" in result.problems[0]
    assert not _check("upright", -9.0, None).wrong_tilt


def test_a_wrong_tilt_gets_one_more_redo_than_other_problems():
    from geometry.run_plan import MAX_REDO_PER_SEGMENT, MAX_SIDE_REDO_PER_SEGMENT
    assert MAX_SIDE_REDO_PER_SEGMENT == MAX_REDO_PER_SEGMENT + 1


def _tilt_recording(tmp_path, sym, measured=20.0):
    """一段 tilt-left 的錄製，CSV 標頭記著量角器讀數。"""
    from pathlib import Path
    from geometry.recording import Recording, Session
    from geometry.smoothing import RollingAngle
    csv = Path(tmp_path) / "sessions" / "S02" / "tilt-left-1.csv"
    csv.parent.mkdir(parents=True, exist_ok=True)
    csv.write_text(f"# measured_angle_deg={measured:g}\nframe\n", encoding="utf-8")
    session = Session()
    for _ in range(98):
        session.add((1.0, sym))
    return Recording(session=session, ca_window=RollingAngle(30), sym_window=RollingAngle(30),
                     rejected=2, frames=100, log_path=csv, condition="tilt-left", trial=1,
                     azimuths=[40.0] * 98)


def _checker(tmp_path, monkeypatch, replies):
    from types import SimpleNamespace
    import posture
    answers = list(replies)
    monkeypatch.setattr("builtins.input", lambda prompt="": answers.pop(0))
    args = SimpleNamespace(out_dir=tmp_path / "sessions", subject="S02")
    return posture._plan_checker(args)


def test_a_segment_bent_the_wrong_way_gets_a_second_redo(tmp_path, monkeypatch, capsys):
    """2026-12-16：重量一次之後還是彎反，舊規則直接留下來進分析。現在多給一次。"""
    check = _checker(tmp_path, monkeypatch, ["y", "y"])
    actions = [check(_tilt_recording(tmp_path, -10.0), [_tilt_recording(tmp_path, -10.0)],
                     None, False) for _ in range(3)]
    assert actions == ["redo", "redo", "keep"]
    assert "已經重量過" in capsys.readouterr().out


def test_other_problems_still_get_only_one_redo(tmp_path, monkeypatch):
    """略過率太高這類問題維持一次，不因為側傾放寬而跟著變多。"""
    check = _checker(tmp_path, monkeypatch, ["y"])

    def bad():
        recording = _tilt_recording(tmp_path, +15.0)
        return __import__("dataclasses").replace(recording, rejected=40, frames=138)
    actions = [check(bad(), [bad()], None, False) for _ in range(2)]
    assert actions == ["redo", "keep"]


def test_the_protractor_reading_is_taken_from_the_csv_header(tmp_path, monkeypatch, capsys):
    """量角器 20°、θ_sym −0.4°：靠標頭的讀數才知道是沒彎到。"""
    check = _checker(tmp_path, monkeypatch, ["n"])
    recording = _tilt_recording(tmp_path, -0.4)
    assert check(recording, [recording], None, False) == "keep"
    assert "沒彎到" in capsys.readouterr().out


def test_tilt_instructions_name_the_shoulder_and_forbid_shifting():
    """2026-12-16：受試者整個人挪過去或只歪頭，肩線沒傾斜。指導語要講明哪一側肩膀往下。"""
    from geometry.study import condition_brief
    left, right = condition_brief("tilt-left"), condition_brief("tilt-right")
    assert "讓左肩往下" in left and "腰往左邊彎" in left and "不要整個人移動" in left
    assert "讓右肩往下" in right and "腰往右邊彎" in right
    assert "頭與肩膀一起動" not in left + right
    import posture
    _, en = posture._study_instruction("tilt-left", label="左傾 20°", target=20.0)
    assert "left shoulder down" in en and "tilt left 20 deg" in en


def test_the_instructions_fit_the_three_reserved_preview_lines():
    """指示文字超過預留的三行，引導預覽就比量測面板高，切換時視窗會跳。"""
    import glob
    import pytest
    import posture
    from geometry.study import condition_label
    from view import overlay
    from view.text import TextPainter
    fonts = glob.glob("C:/Windows/Fonts/msjh.ttc") + glob.glob(
        "/usr/share/fonts/**/NotoSansCJK*.tt[cf]", recursive=True)
    if not fonts:
        pytest.skip("沒有中文字型")
    for lang in ("zh", "en"):
        painter = TextPainter(fonts[0], lang=lang)
        for width in (640, 1280):
            limit = (width - 2 * overlay.SIDE - 16
                     - painter.width("00s", "00s", overlay.COUNT_SIZE, True) - 24)
            for condition, target in (("tilt-left", 30.0), ("tilt-right", 30.0),
                                      ("forward", None), ("upright", None)):
                text = posture._study_instruction(
                    condition, label=condition_label(condition, target), target=target)
                lines = overlay._wrap(*text, painter, overlay.PREVIEW_SIZE, limit)
                assert len(lines) <= overlay.PREVIEW_LINES, (lang, width, condition)
