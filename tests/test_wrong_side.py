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
