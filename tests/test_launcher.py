from pathlib import Path

from view.launcher import LaunchRequest, command_for, validate


def test_monitor_command_uses_the_existing_monitor_parser() -> None:
    request = LaunchRequest(mode="monitor", calibration=Path("stereo.npz"), camera="auto")
    assert command_for(request) == [
        "monitor", "--calibration", "stereo.npz", "--camera", "auto",
        "--precision", "fp32", "--device", "cuda", "--display", "--display-lang", "en",
    ]


def test_run_plan_keeps_the_plan_as_a_positional_argument() -> None:
    request = LaunchRequest(mode="run-plan", calibration=Path("stereo.npz"),
                            subject="P01", plan=Path("plans/selftest.json"))
    command = command_for(request)
    assert command[:9] == [
        "run-plan", "--calibration", "stereo.npz", "--camera", "auto",
        "--precision", "fp32", "--device", "cuda",
    ]
    assert command[9:] == [
        str(Path("plans/selftest.json")), "--subject", "P01", "--display",
        "--display-width", "720", "--display-lang", "en",
    ]


def test_run_plan_requires_a_subject_before_launching(tmp_path: Path) -> None:
    calibration = tmp_path / "stereo.npz"
    plan = tmp_path / "plan.json"
    calibration.touch()
    plan.touch()
    request = LaunchRequest(mode="run-plan", calibration=calibration, plan=plan)
    assert validate(request) is not None
