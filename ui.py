"""坐姿監測桌面控制台。

啟動：``python ui.py``

這個視窗是 CLI 的操作入口，而不是另一套量測程式。即時畫面、預檢與
run-plan 都仍由 ``posture.py`` 執行，因此資料格式與量測規則不會分岔。
"""
from __future__ import annotations

import codecs
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from view.console import terminal_ops  # noqa: E402
from view.launcher import (LaunchRequest, child_environment,  # noqa: E402
                           command_for, validate)
from view.progress import SubjectProgressWindow  # noqa: E402

# 輸出視窗最多留幾行，monitor 跑久了不會愈來愈慢。
MAX_CONSOLE_LINES = 5000
# 送出停止訊號之後等多久，還沒結束就直接終止（毫秒）。
STOP_GRACE_MS = 8000


class ControlPanel(ttk.Frame):
    """把既有的量測流程放進一個現場可用的控制台。"""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, padding=18)
        self.grid(sticky="nsew")
        master.columnconfigure(0, weight=1)
        master.rowconfigure(0, weight=1)

        self.calibration = tk.StringVar(value="data/calibration_output/stereo.npz")
        self.camera = tk.StringVar(value="auto")
        self.precision = tk.StringVar(value="fp32")
        self.device = tk.StringVar(value="cuda")
        self.display_lang = tk.StringVar(value="en")
        self.subject = tk.StringVar()
        self.plan = tk.StringVar(value="plans/selftest.json")
        self.status = tk.StringVar(value="Ready. Run preflight before a measurement.")
        self.answer = tk.StringVar()
        self.output: queue.Queue[str | None] = queue.Queue()
        self.process: subprocess.Popen[bytes] | None = None
        self._pending_cr = False
        self._stop_job: str | None = None

        self._build()
        self.after(80, self._drain_output)

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        ttk.Label(self, text="Posture Monitor", style="Title.TLabel").grid(
            row=0, column=0, sticky="w")
        ttk.Label(self, text="Stereo posture monitoring control panel").grid(
            row=1, column=0, sticky="w", pady=(0, 12))

        shared = ttk.LabelFrame(self, text="Common settings", padding=12)
        shared.grid(row=2, column=0, sticky="ew")
        shared.columnconfigure(1, weight=1)
        self._path_row(shared, 0, "Calibration", self.calibration, "Select stereo calibration", False)
        ttk.Label(shared, text="Camera").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(shared, textvariable=self.camera, width=16).grid(row=1, column=1, sticky="w", pady=4)
        ttk.Label(shared, text="Precision").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Combobox(shared, textvariable=self.precision, values=("fp32", "fp16"),
                     state="readonly", width=13).grid(row=2, column=1, sticky="w", pady=4)
        ttk.Label(shared, text="Device").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(shared, textvariable=self.device, values=("cuda", "cpu"),
                     state="readonly", width=13).grid(row=3, column=1, sticky="w", pady=4)
        ttk.Label(shared, text="Display language").grid(row=4, column=0, sticky="w", pady=4)
        ttk.Combobox(shared, textvariable=self.display_lang, values=("en", "zh"),
                     state="readonly", width=13).grid(row=4, column=1, sticky="w", pady=4)

        actions = ttk.LabelFrame(self, text="Actions", padding=12)
        actions.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        actions.columnconfigure(1, weight=1)
        ttk.Button(actions, text="Run preflight", command=lambda: self._start("preflight")).grid(
            row=0, column=0, sticky="w", pady=3)
        ttk.Label(actions, text="Check version, camera, resolution, keypoints and geometry before measuring.",
                  wraplength=600).grid(row=0, column=1, sticky="w", padx=(12, 0))
        ttk.Button(actions, text="Start live monitor", command=lambda: self._start("monitor")).grid(
            row=1, column=0, sticky="w", pady=3)
        ttk.Label(actions, text="Use C in the video window to take a baseline; use Q to stop.",
                  wraplength=600).grid(row=1, column=1, sticky="w", padx=(12, 0))
        ttk.Button(actions, text="View participant progress", command=self._show_progress).grid(
            row=2, column=0, sticky="w", pady=3)
        ttk.Label(actions, text="Show completed, partial and redo-needed trips from existing session data.",
                  wraplength=600).grid(row=2, column=1, sticky="w", padx=(12, 0))
        ttk.Separator(actions).grid(row=3, column=0, columnspan=2, sticky="ew", pady=8)
        ttk.Label(actions, text="Subject ID").grid(row=4, column=0, sticky="w", pady=4)
        ttk.Entry(actions, textvariable=self.subject, width=20).grid(row=4, column=1, sticky="w", pady=4)
        self._path_row(actions, 5, "Measurement plan", self.plan, "Select run-plan JSON", True)
        ttk.Button(actions, text="Start guided measurement", command=lambda: self._start("run-plan")).grid(
            row=6, column=0, sticky="w", pady=(6, 0))
        ttk.Label(actions, text="Assigns the order group automatically and records it. Do not choose a group manually.",
                  wraplength=600).grid(row=6, column=1, sticky="w", padx=(12, 0), pady=(6, 0))

        console_frame = ttk.LabelFrame(self, text="Run output", padding=8)
        console_frame.grid(row=4, column=0, sticky="nsew", pady=(12, 0))
        self.rowconfigure(4, weight=1)
        console_frame.columnconfigure(0, weight=1)
        console_frame.rowconfigure(0, weight=1)
        self.console = tk.Text(console_frame, height=14, wrap="word", state="disabled",
                               background="#141414", foreground="#e8e8e8", insertbackground="white")
        self.console.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(console_frame, orient="vertical", command=self.console.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.console.configure(yscrollcommand=scrollbar.set)

        # run-plan 會問桌高、量角器、「坐定後按 Enter」，這些都要能在這裡回答。
        answer_row = ttk.Frame(console_frame)
        answer_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        answer_row.columnconfigure(1, weight=1)
        ttk.Label(answer_row, text="Answer").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.answer_entry = ttk.Entry(answer_row, textvariable=self.answer, state="disabled")
        self.answer_entry.grid(row=0, column=1, sticky="ew")
        self.answer_entry.bind("<Return>", self._send)
        self.send_button = ttk.Button(answer_row, text="Send (Enter)", command=self._send,
                                      state="disabled")
        self.send_button.grid(row=0, column=2, padx=(8, 0))

        footer = ttk.Frame(self)
        footer.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status).grid(row=0, column=0, sticky="w")
        self.stop_button = ttk.Button(footer, text="Stop safely", command=self._stop, state="disabled")
        self.stop_button.grid(row=0, column=1, sticky="e")

    def _path_row(self, parent: ttk.Widget, row: int, label: str, variable: tk.StringVar,
                  title: str, plan: bool) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=4)
        def choose() -> None:
            types = [("JSON files", "*.json")] if plan else [("Calibration files", "*.npz")]
            selected = filedialog.askopenfilename(parent=self, title=title, initialdir=str(ROOT), filetypes=types)
            if selected:
                variable.set(self._relative(Path(selected)))
        ttk.Button(parent, text="Browse…", command=choose).grid(row=row, column=2, padx=(8, 0), pady=4)

    @staticmethod
    def _relative(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(ROOT))
        except ValueError:
            return str(path)

    def _request(self, mode: str) -> LaunchRequest:
        return LaunchRequest(
            mode=mode,  # type: ignore[arg-type]
            calibration=(ROOT / self.calibration.get()).resolve(),
            camera=self.camera.get(), precision=self.precision.get(), device=self.device.get(),
            display_lang=self.display_lang.get(), subject=self.subject.get(),
            plan=(ROOT / self.plan.get()).resolve(),
        )

    def _show_progress(self) -> None:
        plan = (ROOT / self.plan.get()).resolve()
        if not plan.is_file():
            messagebox.showerror("Check settings", f"Measurement plan not found: {plan}", parent=self)
            return
        SubjectProgressWindow(self, ROOT, plan)

    def _start(self, mode: str) -> None:
        if self.process is not None:
            messagebox.showinfo("Posture Monitor", "A task is already running.", parent=self)
            return
        request = self._request(mode)
        problem = validate(request)
        if problem:
            messagebox.showerror("Check settings", problem, parent=self)
            return
        argv = [sys.executable, str(ROOT / "posture.py"), *command_for(request)]
        self._append("$ " + subprocess.list2cmdline(argv) + "\n\n")
        if self._launch(argv):
            self.status.set(f"Running {mode}…")

    def _launch(self, argv: list[str]) -> bool:
        """開子程序。stdin 接管線：run-plan 的提問要靠輸入框回答，沒接的話
        用 pythonw 開時第一個量角器問題就因為讀不到鍵盤而結束。"""
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            self.process = subprocess.Popen(
                argv, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, env=child_environment(), creationflags=flags,
            )
        except OSError as exc:
            self._append(f"Could not start: {exc}\n")
            self.status.set("Could not start the task.")
            return False
        self.stop_button.configure(state="normal")
        self.answer_entry.configure(state="normal")
        self.send_button.configure(state="normal")
        self.answer_entry.focus_set()
        threading.Thread(target=self._read_output, args=(self.process,), daemon=True).start()
        return True

    def _read_output(self, process: subprocess.Popen[bytes]) -> None:
        """讀到多少送多少，不等換行。

        `input()` 的提示沒有換行，逐行讀的話要等到使用者回答之後才看得到問題；
        逐幀進度用 `\\r` 更新，也沒有換行。
        """
        assert process.stdout is not None
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        while True:
            chunk = process.stdout.read1(4096)
            if not chunk:
                break
            text = decoder.decode(chunk)
            if text:
                self.output.put(text)
        tail = decoder.decode(b"", final=True)
        if tail:
            self.output.put(tail)
        code = process.wait()
        self.output.put(f"\nProcess finished with exit code {code}.\n")
        self.output.put(None)

    def _drain_output(self) -> None:
        try:
            while True:
                item = self.output.get_nowait()
                if item is None:
                    self._finished()
                else:
                    self._append(item)
        except queue.Empty:
            pass
        self.after(80, self._drain_output)

    def _finished(self) -> None:
        self.process = None
        if self._stop_job is not None:
            self.after_cancel(self._stop_job)
            self._stop_job = None
        self.stop_button.configure(state="disabled")
        self.answer_entry.configure(state="disabled")
        self.send_button.configure(state="disabled")
        self.status.set("Ready.")

    def _append(self, text: str) -> None:
        """照終端機的方式畫：`\\r` 蓋掉目前這一行，不是另開一行。"""
        ops, self._pending_cr = terminal_ops(text, self._pending_cr)
        self.console.configure(state="normal")
        for kind, value in ops:
            if kind == "newline":
                self.console.insert("end", "\n")
                continue
            if kind == "overwrite":
                self.console.delete("end-1c linestart", "end-1c")
            self.console.insert("end", value)
        lines = int(self.console.index("end-1c").split(".")[0])
        if lines > MAX_CONSOLE_LINES:
            self.console.delete("1.0", f"{lines - MAX_CONSOLE_LINES}.0")
        self.console.see("end")
        self.console.configure(state="disabled")

    def _send(self, _event=None) -> None:
        """把輸入框的字送給子程序，當作在終端機打了一行。"""
        process = self.process
        if process is None or process.poll() is not None or process.stdin is None:
            return
        text = self.answer.get()
        self.answer.set("")
        self._append(text + "\n")                  # 終端機會回顯，這裡也要
        try:
            process.stdin.write((text + "\n").encode("utf-8"))
            process.stdin.flush()
        except OSError as exc:
            self._append(f"Could not send the answer: {exc}\n")

    def _stop(self) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        self.status.set("Stopping…")
        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                process.send_signal(signal.SIGINT)
        except OSError as exc:
            # 沒有主控台（例如用 pythonw 開的）就送不出 Ctrl+Break，直接終止。
            self._append(f"Could not send stop signal ({exc}); terminating.\n")
            process.terminate()
            return
        # posture.py 收到訊號會把這一段的資料收尾；等不到就終止，不讓相機一直被佔著。
        if self._stop_job is None:
            self._stop_job = self.after(STOP_GRACE_MS, self._force_stop)

    def _force_stop(self) -> None:
        self._stop_job = None
        process = self.process
        if process is not None and process.poll() is None:
            self._append("The task did not stop in time; terminating it.\n")
            process.terminate()

    def close(self) -> None:
        """關視窗。子程序還在跑的話它還佔著相機，下次開會開不起來，所以先停它。"""
        process = self.process
        if process is not None and process.poll() is None:
            if not messagebox.askyesno(
                    "Posture Monitor",
                    "A task is still running and holds the camera.\n"
                    "Stop it and close the window?", parent=self):
                return
            self._stop()
            self._close_when_stopped(process)
            return
        self.winfo_toplevel().destroy()

    def _close_when_stopped(self, process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            self.after(200, self._close_when_stopped, process)
        else:
            self.winfo_toplevel().destroy()


def main() -> None:
    root = tk.Tk()
    root.title("Posture Monitor")
    root.minsize(760, 660)
    style = ttk.Style(root)
    style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"))
    panel = ControlPanel(root)
    root.protocol("WM_DELETE_WINDOW", panel.close)
    root.mainloop()


if __name__ == "__main__":
    main()
