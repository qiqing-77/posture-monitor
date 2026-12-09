"""桌面控制台要交給既有 CLI 的命令列。

這裡刻意只負責把介面上的少數必要欄位轉成 argv，不載入相機、模型或
``posture.py``。量測行為仍完全由同一套 argparse 與既有子指令決定；特別是
正式量測的 run-plan 不會在 GUI 裡另抄一份預設值。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


Mode = Literal["monitor", "preflight", "run-plan"]


@dataclass(frozen=True)
class LaunchRequest:
    """控制台可安全設定的共同選項。"""

    mode: Mode
    calibration: Path = Path("data/calibration_output/stereo.npz")
    camera: str = "auto"
    precision: str = "fp32"
    device: str = "cuda"
    display_lang: str = "en"
    subject: str = ""
    plan: Path = Path("plans/selftest.json")


def validate(request: LaunchRequest) -> str | None:
    """回傳可直接顯示給操作者的第一個設定問題。"""
    if not request.calibration.is_file():
        return f"找不到標定檔：{request.calibration}"
    if request.mode == "run-plan":
        if not request.subject.strip():
            return "引導量測需要受試者代號，例如 P01。"
        if not request.plan.is_file():
            return f"找不到計畫檔：{request.plan}"
    return None


def command_for(request: LaunchRequest) -> list[str]:
    """建立交給 ``posture.py`` 的 argv（不含 Python 與程式檔）。"""
    command = [
        request.mode,
        "--calibration", str(request.calibration),
        "--camera", request.camera.strip() or "auto",
        "--precision", request.precision,
        "--device", request.device,
    ]
    if request.mode == "monitor":
        # 監測是給現場操作用；沒有疊圖視窗就不算完整的控制台體驗。
        command += ["--display", "--display-lang", request.display_lang]
    elif request.mode == "run-plan":
        # plan 是這個子指令唯一的位置參數，其他量測參數仍交給同一個 parser。
        command += [str(request.plan), "--subject", request.subject.strip(),
                    # 引導量測只需要看得到受試者與指示；720px 足夠確認姿勢，
                    # 也不會讓操作者為了看預覽而開一個大畫面。
                    "--display", "--display-width", "720",
                    "--display-lang", request.display_lang]
    return command
