"""桌面控制台的文字處理、子程序環境與（有圖形環境時）整個面板。

面板的測試需要能開 Tk 視窗，沒有圖形環境就略過；其餘是純函式。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from view.console import terminal_ops
from view.launcher import LaunchRequest, child_environment, validate


# ---- \r 蓋掉目前這一行 --------------------------------------------------

def test_a_carriage_return_overwrites_the_current_line():
    ops, pending = terminal_ops("A\rB\rC\n")
    assert ops == [("insert", "A"), ("overwrite", "B"), ("overwrite", "C"),
                   ("newline", "")]
    assert pending is False


def test_crlf_is_just_a_newline():
    ops, _ = terminal_ops("one\r\ntwo\r\n")
    assert ops == [("insert", "one"), ("newline", ""), ("insert", "two"), ("newline", "")]


def test_a_crlf_split_across_two_reads_is_still_a_newline():
    """輸出是一塊一塊讀的，\\r\\n 可能剛好被切開。"""
    first, pending = terminal_ops("line\r")
    second, pending = terminal_ops("\nnext", pending)
    assert first == [("insert", "line")] and pending is False
    assert second == [("newline", ""), ("insert", "next")]


def test_a_progress_line_split_across_reads_still_overwrites():
    _, pending = terminal_ops("frame 1")
    ops, pending = terminal_ops("\r", pending)
    assert ops == [] and pending is True
    ops, pending = terminal_ops("frame 2", pending)
    assert ops == [("overwrite", "frame 2")] and pending is False


def test_plain_text_is_one_insert():
    assert terminal_ops("坐定後按 Enter ") == ([("insert", "坐定後按 Enter ")], False)
    assert terminal_ops("") == ([], False)


# ---- 子程序環境 ---------------------------------------------------------

def test_the_child_writes_utf8_and_does_not_buffer():
    env = child_environment()
    assert env["PYTHONUTF8"] == "1" and env["PYTHONUNBUFFERED"] == "1"


def test_a_child_with_that_environment_prints_chinese_through_a_pipe():
    out = subprocess.run([sys.executable, "-c", "print('坐姿')"], capture_output=True,
                         env=child_environment()).stdout
    assert out.decode("utf-8").strip() == "坐姿"


def test_the_run_plan_subject_rule_is_checked_in_the_window(tmp_path: Path):
    calibration, plan = tmp_path / "s.npz", tmp_path / "p.json"
    calibration.touch()
    plan.touch()
    for bad in ("../x", "a b", "受試者"):
        request = LaunchRequest(mode="run-plan", calibration=calibration, plan=plan,
                                subject=bad)
        assert validate(request) is not None, bad
    ok = LaunchRequest(mode="run-plan", calibration=calibration, plan=plan, subject="S02")
    assert validate(ok) is None


# ---- 面板 ---------------------------------------------------------------

@pytest.fixture
def panel():
    tk = pytest.importorskip("tkinter")
    # Windows 上連續建立 Tk 偶爾會丟「Can't find a usable init.tcl」，隔一下再開
    # 就好；重試幾次，真的開不起來（沒有圖形環境）才略過。
    for _ in range(6):
        try:
            root = tk.Tk()
            break
        except tk.TclError as exc:
            failure = exc
            time.sleep(0.5)
    else:
        pytest.skip(f"沒有圖形環境：{failure}")
    import ui

    root.withdraw()
    try:
        yield ui.ControlPanel(root)
    finally:
        root.destroy()


def _pump(panel, until, seconds=8.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        panel.update()
        if until():
            return True
        time.sleep(0.02)
    return False


def _console(panel) -> str:
    return panel.console.get("1.0", "end-1c")


CHILD = (
    "import sys\n"
    "print('Q1?', end='', flush=True)\n"           # 提示沒有換行，和 input() 一樣
    "a = sys.stdin.readline().strip()\n"
    "print('got', a, flush=True)\n"
)


def test_the_panel_can_answer_a_question_that_has_no_newline(panel):
    assert panel._launch([sys.executable, "-c", CHILD])
    assert _pump(panel, lambda: "Q1?" in _console(panel)), "沒換行的提示要立刻看得到"
    panel.answer.set("坐正")
    panel._send()
    assert _pump(panel, lambda: panel.process is None)
    text = _console(panel)
    assert "got 坐正" in text and "exit code 0" in text
    assert str(panel.answer_entry.cget("state")) == "disabled"


def test_progress_lines_overwrite_instead_of_flooding(panel):
    script = ("import sys\n"
              "for i in range(300): sys.stdout.write('\\rframe %d' % i)\n"
              "sys.stdout.write('\\nend\\n')\n")
    assert panel._launch([sys.executable, "-c", script])
    assert _pump(panel, lambda: panel.process is None)
    lines = [line for line in _console(panel).splitlines() if line.strip()]
    assert "frame 299" in _console(panel)
    assert "frame 150" not in _console(panel)
    assert len(lines) < 10, lines


def test_stop_ends_a_child_that_ignores_the_signal(panel, monkeypatch):
    import ui

    monkeypatch.setattr(ui, "STOP_GRACE_MS", 300)
    script = ("import signal, time\n"
              "signal.signal(getattr(signal, 'SIGBREAK', signal.SIGINT), signal.SIG_IGN)\n"
              "print('ready', flush=True)\n"
              "time.sleep(60)\n")
    assert panel._launch([sys.executable, "-c", script])
    assert _pump(panel, lambda: "ready" in _console(panel))
    panel._stop()
    assert _pump(panel, lambda: panel.process is None, seconds=10)
    assert "did not stop in time" in _console(panel)
