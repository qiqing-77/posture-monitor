"""既有量測資料的受試者進度視圖。

視圖只讀 ``posture.py subjects --json`` 的輸出；進度判定仍在 run-plan 的
``trip_progress``，避免 GUI 以檔名自行推測 A/B 組或側傾段的完成狀態。
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from .launcher import child_environment


_STATUS = {
    "not_started": ("Not started", "#e7e7e7"),
    "partial": ("Partial", "#ffe5a0"),
    "redo": ("Redo", "#f7c2c2"),
    "complete": ("Complete", "#c7e8c7"),
}


def read_progress(project_root: Path, plan: Path,
                  sessions: Path | None = None) -> dict:
    """用現有 CLI 取得進度，保證與 ``python posture.py subjects`` 一致。"""
    sessions = project_root / "data" / "sessions" if sessions is None else sessions
    try:
        result = subprocess.run(
            [sys.executable, str(project_root / "posture.py"), "subjects", str(plan),
             "--out-dir", str(sessions), "--json"],
            cwd=project_root, capture_output=True, text=True, encoding="utf-8",
            errors="replace",
            # 子程序輸出的編碼要與這裡解碼的一致，見 child_environment。
            env=child_environment(),
        )
    except OSError as exc:
        raise RuntimeError(f"Could not run the progress command: {exc}") from exc
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip() or "Could not read participant progress."
        raise RuntimeError(message)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("The progress command did not return valid JSON.") from exc


class SubjectProgressWindow(tk.Toplevel):
    """用顏色加文字顯示每位受試者每趟的完成狀態。"""

    def __init__(self, parent: tk.Misc, project_root: Path, plan: Path) -> None:
        super().__init__(parent)
        self.project_root = project_root
        self.plan = plan
        self._loading = False
        self._outcome: tuple[str, object] | None = None
        self.title("Participant progress")
        self.minsize(900, 430)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, padding=(14, 14, 14, 8))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        self.caption = ttk.Label(header, text="Loading participant progress…")
        self.caption.grid(row=0, column=0, sticky="w")
        ttk.Button(header, text="Refresh", command=self.refresh).grid(row=0, column=1, sticky="e")

        outer = ttk.Frame(self, padding=(14, 0, 14, 14))
        outer.grid(row=1, column=0, sticky="nsew")
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(outer, highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(outer, orient="vertical", command=self.canvas.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=scroll.set)
        self.grid_frame = ttk.Frame(self.canvas)
        self.grid_window = self.canvas.create_window((0, 0), window=self.grid_frame, anchor="nw")
        self.grid_frame.bind("<Configure>", self._on_frame_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.refresh()

    def _on_frame_configure(self, _event=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event) -> None:
        self.canvas.itemconfigure(self.grid_window, width=event.width)

    def refresh(self) -> None:
        """在背景讀進度，讀完再畫。16 位受試者要分析全部的 CSV，同步讀會讓視窗凍住。"""
        if self._loading:
            return
        self._loading = True
        self._outcome = None
        self.caption.configure(text="Loading participant progress…")
        threading.Thread(target=self._load, daemon=True).start()
        self.after(100, self._poll)

    def _load(self) -> None:
        # 只放結果，不碰 Tk：Tk 的元件只能在主執行緒操作。
        try:
            self._outcome = ("ok", read_progress(self.project_root, self.plan))
        except Exception as exc:  # noqa: BLE001  任何失敗都要回到畫面上，不能讓執行緒默默死掉
            self._outcome = ("error", str(exc))

    def _poll(self) -> None:
        if not self.winfo_exists():
            return
        if self._outcome is None:
            self.after(100, self._poll)
            return
        self._loading = False
        kind, value = self._outcome
        if kind == "error":
            self.caption.configure(text="Could not read participant progress.")
            messagebox.showerror("Participant progress", str(value), parent=self)
            return
        try:
            self._render(value)
        except (KeyError, TypeError, ValueError) as exc:
            messagebox.showerror(
                "Participant progress",
                f"The progress data was not in the expected format: {exc!r}", parent=self)

    def _render(self, data: dict) -> None:
        for child in self.grid_frame.winfo_children():
            child.destroy()
        subjects = data["subjects"]
        self.caption.configure(text=f"{data['plan']} · {len(subjects)} registered participant(s)")
        trips = data["trips"]
        headings = ["ID", "Group", *[trip["id"] for trip in trips], "Notes", "Last measured"]
        for column, text in enumerate(headings):
            ttk.Label(self.grid_frame, text=text, font=("Segoe UI", 9, "bold")).grid(
                row=0, column=column, sticky="ew", padx=2, pady=(0, 5))
            self.grid_frame.columnconfigure(column, weight=3 if 2 <= column < 2 + len(trips) else 1)

        if not subjects:
            ttk.Label(self.grid_frame, text="No registered participants have measurement data yet.").grid(
                row=1, column=0, columnspan=len(headings), sticky="w", pady=12)
        for row, person in enumerate(subjects, start=1):
            ttk.Label(self.grid_frame, text=person["subject"]).grid(row=row, column=0, sticky="w", padx=2, pady=2)
            ttk.Label(self.grid_frame, text=person["group"]).grid(row=row, column=1, sticky="w", padx=2, pady=2)
            notes = []
            for offset, trip in enumerate(person["trips"]):
                text, colour = _STATUS[trip["state"]]
                tk.Label(self.grid_frame, text=text, background=colour, padx=8, pady=4).grid(
                    row=row, column=2 + offset, sticky="ew", padx=2, pady=2)
                notes += trip["missing"] + trip["issues"]
            ttk.Label(self.grid_frame, text="; ".join(notes) or "—", wraplength=300).grid(
                row=row, column=2 + len(trips), sticky="w", padx=4, pady=2)
            timestamp = person["last_measured"]
            ttk.Label(self.grid_frame, text=timestamp.replace("T", " ") if timestamp else "—").grid(
                row=row, column=3 + len(trips), sticky="w", padx=2, pady=2)

        legend = ttk.Frame(self.grid_frame)
        legend.grid(row=len(subjects) + 2, column=0, columnspan=len(headings), sticky="w", pady=(12, 0))
        ttk.Label(legend, text="Status: ").pack(side="left")
        for key in ("complete", "partial", "redo", "not_started"):
            text, colour = _STATUS[key]
            tk.Label(legend, text=text, background=colour, padx=6, pady=2).pack(side="left", padx=(0, 5))
        if data["unregistered"]:
            ttk.Label(self.grid_frame, text="Unregistered folders: " + ", ".join(data["unregistered"])).grid(
                row=len(subjects) + 3, column=0, columnspan=len(headings), sticky="w", pady=(8, 0))
