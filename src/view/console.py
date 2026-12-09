"""控制台輸出視窗要的文字處理。沒有 tkinter，所以測得起來。

`posture.py` 的逐幀那一行是用 `\\r` 原地更新的（`_print_line`），終端機會把它
畫在同一行上。Tk 的 Text 不認得 `\\r`，直接插進去的話每一幀都是新的一行，
monitor 一分鐘就是幾百行，視窗愈來愈慢。這裡把輸出拆成「插入」「換行」
「覆蓋目前這一行」三種動作，讓視窗照終端機的方式畫。
"""
from __future__ import annotations

import re
from typing import Literal

Op = tuple[Literal["insert", "newline", "overwrite"], str]

_TOKENS = re.compile(r"(\r\n|\r|\n)")


def terminal_ops(text: str, pending_cr: bool = False) -> tuple[list[Op], bool]:
    """把一段輸出轉成動作，回傳 (動作, 結尾是不是停在還沒收到內容的 `\\r`)。

    `\\r` 之後的第一段文字要蓋掉目前這一行；`\\r\\n` 與 `\\n` 都只是換行。
    輸出是一塊一塊讀進來的，`\\r\\n` 可能剛好被切在兩塊中間，所以 `\\r` 的狀態
    要由呼叫端帶到下一塊（pending_cr）。
    """
    ops: list[Op] = []
    for token in _TOKENS.split(text):
        if not token:
            continue
        if token in ("\r\n", "\n"):
            ops.append(("newline", ""))
            pending_cr = False
        elif token == "\r":
            pending_cr = True
        elif pending_cr:
            ops.append(("overwrite", token))
            pending_cr = False
        else:
            ops.append(("insert", token))
    return ops, pending_cr
