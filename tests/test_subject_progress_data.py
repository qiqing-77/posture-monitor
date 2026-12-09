from datetime import datetime
from pathlib import Path

from geometry.run_plan import ExistingSegment, SubjectRow, load_plan, subject_progress_data


PLAN = load_plan(Path("plans/selftest.json"))


def _segment(condition, trial=1, rate=0.0, target=None):
    return ExistingSegment(condition, trial, rate, target)


def test_progress_data_marks_complete_partial_and_not_started() -> None:
    segments = [
        _segment("natural"), _segment("upright", 1), _segment("forward"),
        _segment("head-forward"), _segment("upright", 2),
        _segment("tilt-right", 1, target=20.0),
    ]
    row = SubjectRow("P01", "A", tuple(segments), datetime(2026, 12, 4, 10, 30))
    data = subject_progress_data(PLAN, [row])
    person = data["subjects"][0]
    assert [trip["state"] for trip in person["trips"]] == [
        "complete", "not_started", "partial", "not_started",
    ]
    assert person["trips"][2]["missing"] == ["tilt-left 20°"]
    assert person["last_measured"] == "2026-12-04T10:30:00"


def test_progress_data_keeps_b_group_display_columns_in_plan_order() -> None:
    row = SubjectRow("P02", "B", (), None)
    data = subject_progress_data(PLAN, [row])
    assert [trip["id"] for trip in data["subjects"][0]["trips"]] == [
        "trip1", "trip4", "tiltA", "tiltB",
    ]
