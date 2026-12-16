"""分析 live 留下的逐幀 CSV。

這一層不碰相機，所以在任何機器上都跑得動。量測在 Jetson 上做，分析可以在別處。

要看的東西分成三類：

**資料的品質。** 可用率、被略過的原因分成幾類。每一幀都因為同一件事被擋掉的時候，
那件事就是問題本身。

**角度的統計。** 平均、單幀散佈、平均值的誤差。誤差不能用 `std/√N`，因為相鄰幀
是相關的（見 uncertainty 模組），所以這裡一併把自相關與區段平均印出來：
區段平均的散佈遠大於白雜訊的預期值，就是相關性的直接證據。

**判定的結果。** CSV 有 `posture` 欄時直接統計，沒有的話（舊檔案，或當時加了
`--no-judge`）就用扣除基準後的角度重播一遍。重播包含移動平均的過期處理，
所以結果與當時執行 `live` 會看到的一致。

重播的好處是可以換參數重跑。誤報率對 `--margin` 有多敏感，這樣才問得出來。
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .baseline import group_rejection_reason
from .judgement import MissCounter, Posture, PostureJudge, windows_are_stale
from .legacy_2d import theta_ca_2d_from_row, theta_sym_2d_from_row
from .pipeline import _PLAUSIBLE_EAR_SHOULDER_MM
from .smoothing import RollingAngle
from .terminal import with_error
from .triangulation import triangulate_points
from .uncertainty import lag1_autocorrelation, standard_error

# 沒有記錄姿勢條件的檔案歸在這一組。2026-09-24 與 09-29 的記錄寫在 condition
# 欄存在之前，而它們的分析價值最高，所以要有一個歸屬而不是被濾掉。
UNLABELLED = "未標註"
# 區段的數量。太少看不出漂移的形狀，太多每一段的平均本身就不穩。
_SEGMENTS = 10
# 相關性的警告線：區段平均的散佈超過白雜訊預期值這個倍數，就值得講出來。
_CORRELATION_FACTOR = 1.5


@dataclass(frozen=True)
class Column:
    """CSV 裡一欄的統計。缺欄或整欄是空的時候不建立。"""

    name: str
    values: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.values.mean())

    @property
    def minimum(self) -> float:
        return float(self.values.min())

    @property
    def maximum(self) -> float:
        return float(self.values.max())

    @property
    def spread(self) -> float:
        return float(self.values.std())


# 有值的幀數低於這兩個下限（取大者）就當資料不足，不報平均與標準差。
_MIN_SPARSE_FRAMES = 30
_MIN_SPARSE_SHARE = 0.10


@dataclass(frozen=True)
class AngleSummary:
    """一個角度在整段量測裡的統計。"""

    name: str
    values: np.ndarray
    # 這個角度「應該有值」的幀數（可用幀）。None 表示不檢查稀疏。
    # θ_KA 要靠髖，髖被桌面擋住時 99% 的幀都沒有值，剩下幾筆的平均沒有意義。
    of_frames: int | None = None

    @property
    def is_sparse(self) -> bool:
        if self.of_frames is None:
            return False
        return self.count < max(_MIN_SPARSE_FRAMES, _MIN_SPARSE_SHARE * self.of_frames)

    @property
    def count(self) -> int:
        return int(self.values.size)

    @property
    def mean(self) -> float:
        return float(self.values.mean())

    @property
    def single_frame_std(self) -> float:
        return float(self.values.std())

    @property
    def minimum(self) -> float:
        return float(self.values.min())

    @property
    def maximum(self) -> float:
        return float(self.values.max())

    @property
    def standard_error(self) -> float | None:
        """已經把相鄰幀的相關性算進去，不是 std/√N。"""
        return standard_error(self.values)

    @property
    def naive_standard_error(self) -> float:
        """std/√N。只用來對照，說明低估了多少。"""
        return float(self.values.std(ddof=1) / np.sqrt(self.values.size))

    @property
    def autocorrelation(self) -> float | None:
        return lag1_autocorrelation(self.values)

    @property
    def segment_means(self) -> np.ndarray:
        """切成等長的區段各自取平均。漂移的形狀看這個。"""
        size = self.count // _SEGMENTS
        if size < 2:
            return np.array([])
        trimmed = self.values[: size * _SEGMENTS].reshape(_SEGMENTS, size)
        return trimmed.mean(axis=1)

    @property
    def white_noise_segment_spread(self) -> float | None:
        """若相鄰幀真的獨立，區段平均該有的散佈。"""
        size = self.count // _SEGMENTS
        if size < 2:
            return None
        return self.single_frame_std / np.sqrt(size)

    @property
    def is_correlated(self) -> bool:
        expected = self.white_noise_segment_spread
        segments = self.segment_means
        if expected is None or segments.size == 0 or expected == 0:
            return False
        return float(segments.std()) > _CORRELATION_FACTOR * expected


@dataclass(frozen=True)
class JudgementReplay:
    """把判定重播一遍的結果。"""

    window: int
    margin: float
    counts: Counter
    transitions: int
    first_over_frame: int | None
    replayed: bool          # True 是重播的，False 是直接讀 CSV 的 posture 欄

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def share(self, posture: str) -> float:
        return 0.0 if self.total == 0 else self.counts[posture] / self.total


@dataclass
class SessionSummary:
    """一份逐幀記錄的完整摘要。"""

    path: Path
    meta: dict[str, str] = field(default_factory=dict)
    frames: int = 0
    usable: int = 0
    duration_s: float | None = None
    reasons: Counter = field(default_factory=Counter)
    reason_examples: dict[str, str] = field(default_factory=dict)
    angles: dict[str, AngleSummary] = field(default_factory=dict)
    columns: dict[str, Column] = field(default_factory=dict)
    has_baseline: bool = False
    judgement: JudgementReplay | None = None
    azimuth_bins: list = field(default_factory=list)
    # 前作 2D θ_CA 與 3D θ_CA 的逐幀配對 (方位角, 3D, 2D)，舊檔沒有像素欄時是空的。
    legacy_pairs: list = field(default_factory=list)
    # 前作 2D 肩線傾斜角與 3D θ_sym 的逐幀配對 (方位角, 3D θ_sym 原始, 2D)。
    legacy_sym_pairs: list = field(default_factory=list)
    # 分析時重算耳肩距的結果（`recheck_ear_shoulder`）。沒給標定檔時是 None。
    ear_shoulder: EarShoulderRecheck | None = None

    @property
    def legacy_2d(self) -> Legacy2DSummary | None:
        return summarise_legacy_pairs(self.legacy_pairs)

    @property
    def subject(self) -> str | None:
        return self.meta.get("subject")

    @property
    def condition(self) -> str | None:
        """姿勢條件。早期的檔案沒有這一項，彙整時要看得出來是「沒記」。"""
        return self.meta.get("condition")

    @property
    def trial(self) -> int | None:
        value = self.meta.get("trial")
        return int(value) if value and value.isdigit() else None

    @property
    def subject_key(self) -> str:
        """分組用的受試者名稱。沒記的檔案也要能歸到一組，不能整批消失。"""
        return self.subject or "?"

    @property
    def condition_key(self) -> str:
        """分組用的姿勢名稱，見 UNLABELLED 的說明。"""
        return self.condition or UNLABELLED

    def angle(self, name: str) -> AngleSummary | None:
        """取某個角度，優先用扣除基準之後的值。

        「扣基準優先、沒有才退回原始」是一項政策判斷，不是隨手寫的查表：
        判定看的是扣除後的角度，所以統計也該用同一個。放在這裡是為了讓
        `analyse_session` 裡那幾個標籤字串只出現一次；分散到各個報表去拼的話，
        改一個標籤會讓其他地方安靜地變成 None。
        """
        return self.angles.get(f"{name} 扣基準") or self.angles.get(f"{name} 原始")

    @property
    def rejected(self) -> int:
        return self.frames - self.usable

    @property
    def rejection_rate(self) -> float:
        return 0.0 if self.frames == 0 else self.rejected / self.frames


def parse_number(text) -> float | None:
    """CSV 或標頭裡的一格數字。空字串、讀不懂、nan、inf 都是 None。
    0 是合法的角度，不能拿它當缺失。

    讀 CSV 的地方都用這一個。各自寫一份的話，只有擋 nan 的那幾份是對的，
    其餘的 nan 會一路進平均與分組。
    """
    if text is None:
        return None
    text = str(text)
    if text.strip() == "":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    # nan、inf 當缺值：不然 nan 會一路進平均與方位角分組（int(nan) 會丟例外）。
    return value if math.isfinite(value) else None


def read_rows(path: Path) -> tuple[list[dict], dict[str, str]]:
    """讀出資料列與標頭的 `# key=value` 區塊。

    註解列用 `#` 開頭，pandas 讀得掉，csv 模組讀不掉，所以在這裡先濾。

    回傳的中繼資料是原樣的字串對照表，缺的鍵就是缺。早期的檔案只有
    `# subject=`，而那幾份的分析價值最高，不能因為少了欄位就拒讀。
    不認得的鍵也照收，日後多記一項不必同步改這裡。
    """
    text = Path(path).read_text(encoding="utf-8").splitlines()
    meta: dict[str, str] = {}
    body = []
    for line in text:
        if line.startswith("#"):
            key, sep, value = line.lstrip("#").strip().partition("=")
            if sep:
                meta[key.strip()] = value.strip()
            continue
        body.append(line)
    if not body:
        raise ValueError(f"{path} 沒有任何資料列")
    rows = list(csv.DictReader(body))
    if not rows:
        raise ValueError(f"{path} 只有標題列，沒有資料。那一次量測可能沒跑起來")
    rows = drop_stale_lead(rows, meta)
    if not rows:
        raise ValueError(f"{path} 只有開頭的舊影格，沒有這一段自己的資料")
    return rows, meta


# 錄製開始前已經丟掉相機緩衝舊影格的 CSV，標頭會有這一列（2026-12-10 起）。
STALE_FRAMES_MARK = "stale_frames_dropped"
# 沒有那一列的舊檔，每段開頭這麼多幀是上一段留在緩衝裡的畫面（實機 V4L2 的 4 個緩衝）。
STALE_LEAD_FRAMES = 4


def has_stale_lead(meta: dict[str, str]) -> bool:
    """這一段開頭是不是混著上一段的舊影格（2026-12-10 修正之前錄的）。

    只認量測程式寫的檔：標頭第一列一定是 `captured_at`（實機 615 份全有）。
    沒有標頭的 CSV 不是這個程式錄的，開頭有沒有舊影格不知道，不動它。
    """
    return "captured_at" in meta and STALE_FRAMES_MARK not in meta


def drop_stale_lead(rows: list[dict], meta: dict[str, str]) -> list[dict]:
    """舊檔去掉開頭的 4 幀。

    修正前每段開始時先讀到相機緩衝裡上一段結束時的 4 張畫面：實機 440 段裡有
    95 段剛好在第 4、5 幀之間 θ_sym 跳 5° 以上。那幾列的姿勢屬於上一段，算進
    這一段的平均、略過率或判定都不對，所以在讀進來的地方統一拿掉。
    靠 frame 欄而不是列數：被略過的幀也有一列，但沒有 frame 欄的話就照列數。
    """
    if not has_stale_lead(meta):
        return rows
    kept = []
    for index, row in enumerate(rows, start=1):
        frame = parse_number(row.get("frame", ""))
        number = index if frame is None else frame
        if number > STALE_LEAD_FRAMES:
            kept.append(row)
    return kept


# 分析時重算耳肩距被擋下的幀，略過原因用這一句開頭，分類時自成一類。
EAR_SHOULDER_RECHECK = "耳肩距不合理（重算）"


@dataclass(frozen=True)
class EarShoulderRecheck:
    """一份 CSV 重算耳肩距的結果。"""

    rejected: int = 0   # 原本 usable=1、重算後改為略過的幀
    unchecked: int = 0  # usable=1、有 θ_CA 但缺耳、肩像素欄，重算不了（2026-11-17 以前的檔）


def _pixel(row: dict, name: str, eye: str) -> tuple[float, float] | None:
    x = parse_number(row.get(f"{name}_{eye}x_px"))
    y = parse_number(row.get(f"{name}_{eye}y_px"))
    return None if x is None or y is None else (x, y)


def _ear_shoulder_pixels(row: dict):
    """θ_CA 當時用的那一側的耳、肩像素座標：(左眼 [耳, 肩], 右眼 [耳, 肩])。

    側別的選法與 `theta_ca_on_available_side` 一樣：右耳與右肩左右眼都有就用右側，
    否則左側。錄製時 `--min-confidence` 預設 0，CSV 記下的點就是當時三角測量的點。
    兩側都不齊時回傳 None。
    """
    for side in ("right", "left"):
        points = [_pixel(row, f"{side}_{part}", eye)
                  for eye in ("l", "r") for part in ("ear", "shoulder")]
        if all(p is not None for p in points):
            return points[:2], points[2:]
    return None


def recheck_ear_shoulder(rows: list[dict], calib) -> EarShoulderRecheck:
    """對 usable=1 的列用像素座標重算耳肩距，不合理的改成略過。**原地修改 rows。**

    錄製端 2026-12-16 起由 `pipeline.unusable_reason` 擋耳肩距不合理的幀（另一個人的
    點被接成耳與肩）。在那之前錄的 CSV 只記了當時的 `usable`，所以分析時用同一個
    門檻、同一份標定重算一次，否則那些幀照樣進平均與 cohort。
    改成略過之後，略過率、角度統計與判定重播都照「當時就擋掉」算；CSV 裡已存的
    `posture` 欄是當時的移動平均，不會跟著變，要比對時用 `--replay`。
    """
    shortest, longest = _PLAUSIBLE_EAR_SHOULDER_MM
    targets, left, right = [], [], []
    unchecked = 0
    for row in rows:
        if row.get("usable") != "1":
            continue
        pixels = _ear_shoulder_pixels(row)
        if pixels is None:
            # 沒有 θ_CA 的幀錄製端也不檢查（`theta_ca_side` 是 None）。
            # 有 θ_CA 卻缺像素欄的是 2026-11-17 以前的檔，重算不了，要讓人知道。
            if parse_number(row.get("theta_ca_deg")) is not None:
                unchecked += 1
            continue
        targets.append(row)
        left.extend(pixels[0])
        right.extend(pixels[1])
    if not targets:
        return EarShoulderRecheck(unchecked=unchecked)
    # 整份一次三角測量：cohort 一次讀十幾萬幀，逐列呼叫 OpenCV 太慢。
    points = triangulate_points(calib, np.array(left, dtype=float), np.array(right, dtype=float))
    lengths = np.linalg.norm(points[0::2] - points[1::2], axis=1)
    rejected = 0
    for row, length in zip(targets, lengths):
        if not math.isfinite(length) or shortest <= length <= longest:
            continue
        row["usable"] = "0"
        row["reject_reason"] = (
            f"{EAR_SHOULDER_RECHECK}：θ_CA 用的那一側耳到肩相距 {length:.0f}mm，"
            f"合理範圍 {shortest:.0f}~{longest:.0f}mm，不會是同一個人身上的兩點")
        rejected += 1
    return EarShoulderRecheck(rejected=rejected, unchecked=unchecked)


def read_checked_rows(path: Path, calibration=None):
    """`read_rows` 加上耳肩距重算：回傳 (rows, meta, EarShoulderRecheck 或 None)。

    kinovea、ratings、profile-ref 這些自己讀 CSV、看 usable 欄的地方都走這裡，
    與 analyse、cohort 用同一個門檻與同一套重算。沒給標定時與 `read_rows` 相同。
    """
    rows, meta = read_rows(path)
    check = None if calibration is None else recheck_ear_shoulder(rows, calibration)
    return rows, meta, check


def ear_shoulder_note(summaries: list[SessionSummary]) -> str:
    """分析結束時印的一行：耳肩距重算擋掉幾幀、有幾幀因為缺像素欄沒檢查到。"""
    return recheck_note([s.ear_shoulder for s in summaries])


def recheck_note(results: list) -> str:
    """幾份 CSV 的 `EarShoulderRecheck` 合起來的一行說明。None（沒重算的檔）不算。"""
    checked = [r for r in results if r is not None]
    rejected = sum(r.rejected for r in checked)
    unchecked = sum(r.unchecked for r in checked)
    shortest, longest = _PLAUSIBLE_EAR_SHOULDER_MM
    text = (f"耳肩距檢查（從像素座標重算，合理範圍 {shortest:.0f}~{longest:.0f}mm）："
            f"{len(checked)} 段裡 {rejected} 幀原本記成可用，改為略過")
    if unchecked:
        text += f"；{unchecked} 個有 θ_CA 的可用幀缺耳、肩像素欄，沒有檢查到"
    return text


def _collect(rows: list[dict], column: str) -> np.ndarray:
    """把一欄裡有值的格子收成陣列。缺欄時回傳空陣列。"""
    if not rows or column not in rows[0]:
        return np.array([])
    values = [parse_number(r.get(column, "")) for r in rows]
    return np.array([v for v in values if v is not None], dtype=float)


def _replay_judgement(
    rows: list[dict], window: int, margin: float
) -> JudgementReplay | None:
    """按照 live 的順序重走一遍判定，包含移動平均的過期處理。

    過期處理要一起重播，否則偵測連續失敗那幾段的狀態會與當時看到的不同。
    """
    judge = PostureJudge(margin_factor=margin)
    ca_window, sym_window = RollingAngle(window), RollingAngle(window)
    # θ_KA 只有 CSV 真的記了扣基準之後的值才重播。舊檔沒有這一欄，或基準沒有這一項，
    # 那一軸不開，重播結果與加這一項之前一樣。
    ka_window = RollingAngle(window)
    ka_misses, ca_misses, sym_misses = MissCounter(), MissCounter(), MissCounter()
    if any(parse_number(r.get("theta_ka_corrected_deg", "")) is not None for r in rows):
        judge.watch_trunk()
    counts: Counter = Counter()
    transitions = 0
    first_over = None
    misses = 0
    seen_any = False

    for row in rows:
        if row.get("usable") == "1":
            misses = 0
            ca = parse_number(row.get("theta_ca_corrected_deg", ""))
            sym = parse_number(row.get("theta_sym_corrected_deg", ""))
            if ca is not None:
                ca_window.add(ca)
                seen_any = True
            if sym is not None:
                sym_window.add(sym)
            ka = parse_number(row.get("theta_ka_corrected_deg", ""))
            if ka is not None:
                ka_window.add(ka)
        else:
            misses += 1
            if windows_are_stale(misses, window):
                ca_window.clear()
                sym_window.clear()
                ka_window.clear()

        ka_present = (row.get("usable") == "1"
                      and parse_number(row.get("theta_ka_corrected_deg", "")) is not None)
        ka_misses.update(ka_window, ka_present)
        # θ_CA、θ_sym 也各自數：某一軸這一幀沒值（例如左肩被擋，θ_sym 算不出來）
        # 時，live 會把它的舊平均清掉，重播要一樣。
        usable = row.get("usable") == "1"
        ca_misses.update(ca_window, usable and parse_number(row.get("theta_ca_corrected_deg", "")) is not None)
        sym_misses.update(sym_window, usable and parse_number(row.get("theta_sym_corrected_deg", "")) is not None)

        *_, verdict = judge.update(ca_window, sym_window, None, ka_window)
        counts[verdict.posture.value] += 1
        if verdict.changed:
            transitions += 1
            if verdict.posture is Posture.OVER and first_over is None:
                first_over = int(parse_number(row.get("frame", "")) or 0)

    if not seen_any:
        return None
    # 判定器從未知起步，第一幀不算變化；之後第一次進入正常或超標是一次變化，
    # 要算：live 會印那一行，CSV 的 posture 欄（_read_judgement）也算。先前這裡
    # 多減了 1，同一段從兩條路徑讀出來的次數會差一。
    return JudgementReplay(window, margin, counts, transitions,
                           first_over, replayed=True)


def _read_judgement(rows: list[dict]) -> JudgementReplay | None:
    """直接讀 CSV 的 posture 欄。當時用什麼參數判的就是什麼結果。"""
    if not rows or "posture" not in rows[0]:
        return None
    # 被砍斷的最後一列缺的欄位是 None 而不是 ""，.get 的預設值不會生效。
    values = [(r.get("posture") or "").strip() for r in rows]
    if not any(values):
        return None
    counts = Counter(v for v in values if v)
    transitions = sum(1 for a, b in zip(values, values[1:]) if a != b and b)
    first_over = next(
        (int(parse_number(r.get("frame", "")) or 0) for r, v in zip(rows, values)
         if v == Posture.OVER.value), None
    )
    return JudgementReplay(0, 0.0, counts, transitions, first_over, replayed=False)


def _used_a_baseline(summary: SessionSummary, meta: dict[str, str]) -> bool:
    """這一段量測有沒有扣除個人基準。

    標頭有記就照標頭。先前只能比對「扣除後的值與原始值是否相同」，那是在
    CSV 還不會自報家門的年代留下的推測，而它在一種真實的情況下會答錯：
    基準剛好是 0.0° 時兩欄完全相同，於是一份有效的量測被標成沒有基準，
    報表跟著印出「這個判定不能當成誤報率」。

    沒有標頭的舊檔案才退回比對。2026-09-24 與 09-29 的記錄都是那個年代的。
    """
    if "baseline_file" in meta or "baseline_theta_ca_deg" in meta:
        return True
    raw = summary.angles.get("θ_CA 原始")
    corrected = summary.angles.get("θ_CA 扣基準")
    if raw is None or corrected is None:
        return False
    if raw.values.shape != corrected.values.shape:
        # 兩欄有值的列數不同，代表同一列不是都有扣基準，至少有一部分扣過了。
        return True
    return not np.allclose(raw.values, corrected.values)


def analyse_session(
    path: Path, window: int = 30, margin: float = 1.0, force_replay: bool = False,
    calibration=None,
) -> SessionSummary:
    """讀一份逐幀 CSV，算出所有要看的數字。

    給了 `calibration`（`StereoCalibrationResult`）才重算耳肩距（`recheck_ear_shoulder`）；
    沒給時照 CSV 的 usable 欄，`summary.ear_shoulder` 是 None，呼叫端要讓人看得到。
    """
    rows, meta = read_rows(path)
    summary = SessionSummary(path=Path(path), meta=meta, frames=len(rows))
    if calibration is not None:
        summary.ear_shoulder = recheck_ear_shoulder(rows, calibration)

    for row in rows:
        if row.get("usable") == "1":
            summary.usable += 1
            continue
        reason = (row.get("reject_reason") or "").strip() or "沒有寫明原因"
        key = group_rejection_reason(reason)
        summary.reasons[key] += 1
        summary.reason_examples.setdefault(key, reason)

    elapsed = _collect(rows, "elapsed_s")
    if elapsed.size:
        summary.duration_s = float(elapsed.max())

    usable_rows = [r for r in rows if r.get("usable") == "1"]
    for label, column in (
        ("θ_CA 原始", "theta_ca_deg"),
        ("θ_sym 原始", "theta_sym_deg"),
        ("θ_CA 扣基準", "theta_ca_corrected_deg"),
        ("θ_sym 扣基準", "theta_sym_corrected_deg"),
        # 舊的記錄沒有 θ_KA 欄，_collect 給空陣列，那一列就不印。
        ("θ_KA 原始", "theta_ka_deg"),
        ("θ_KA 扣基準", "theta_ka_corrected_deg"),
    ):
        values = _collect(usable_rows, column)
        if values.size >= 2:
            of = summary.usable if label.startswith("θ_KA") else None
            summary.angles[label] = AngleSummary(label, values, of_frames=of)

    summary.has_baseline = _used_a_baseline(summary, meta)

    for label, column in (
        ("距離 mm", "distance_mm"),
        ("方位角 °", "azimuth_deg"),
        # 舊的記錄沒有這一欄，_collect 會給空陣列，那一列就不印。
        ("肩部垂直位移 mm", "shoulder_drop_mm"),
        # 雙肩中點的高度（原始值，往上為正）。軀幹前傾與同趟端正坐的配對差值要用。
        ("肩高 mm", "shoulder_height_mm"),
        ("θ_CA 單幀理論誤差 °", "theta_ca_precision_deg"),
        ("共同關鍵點", "shared_keypoints"),
        ("垂直視差 全部 px", "max_vertical_disparity_px"),
        ("垂直視差 角度用 px", "angle_max_vertical_disparity_px"),
    ):
        values = _collect(usable_rows, column)
        values = values[np.isfinite(values)]
        if values.size:
            summary.columns[label] = Column(label, values)

    summary.azimuth_bins = rejection_by_azimuth(rows)
    summary.legacy_pairs = legacy_2d_pairs(rows)
    summary.legacy_sym_pairs = legacy_sym_pairs(rows)
    stored = None if force_replay else _read_judgement(rows)
    summary.judgement = stored or _replay_judgement(rows, window, margin)
    return summary


def correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """兩欄之間的相關係數。長度不同或其中一欄沒有變化時回傳 None。

    用來檢查角度有沒有殘餘的方位角相依性。解剖平面定得對的話這個值該接近 0。
    """
    if a.size != b.size or a.size < 3:
        return None
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


@dataclass(frozen=True)
class Comparison:
    """兩個數字差多少，以及該配著它一起講的兩個比值。

    存在的形式是值物件而不是三個回傳值，因為「只報幾個標準誤差會高估可靠度」
    這件事必須每次都講到。分成 (difference, error, sigma) 三個之後，
    單一 session 的報表與跨受試者的報表各自決定要不要補上後面那個比值，
    兩邊就會慢慢講出不一樣的話。

    - `sigma` 的分母是平均值的誤差，看的是「這個差距量得準不準」。
    - `spread_ratio` 的分母是單幀散佈，看的是「這個差距相對姿勢本身的變異
      大不大」。跨 session 比較實際面對的是後者。
    """

    difference: float
    error: float | None
    spread: float | None = None

    @property
    def sigma(self) -> float | None:
        if self.error is None or self.error == 0:
            return None
        return abs(self.difference) / self.error

    @property
    def spread_ratio(self) -> float | None:
        if self.spread is None or self.spread == 0:
            return None
        return abs(self.difference) / self.spread

    def describe(self) -> str:
        """差距本身那一句。兩個報表共用，才不會一邊有誤差一邊沒有。"""
        shown = with_error(self.difference, self.error)
        if self.sigma is not None:
            shown += f"（{self.sigma:.1f} 個標準誤差）"
        return shown


def compare(a: AngleSummary, b: AngleSummary, spread: float | None = None) -> Comparison:
    """兩段量測差多少。

    spread 沒給的話用兩段裡較大的單幀散佈。取大的是保守的選擇：兩段的穩定度
    不同時，該拿不穩的那一段當尺。
    """
    difference = b.mean - a.mean
    error_a, error_b = a.standard_error, b.standard_error
    combined = (None if error_a is None or error_b is None
                else float(np.hypot(error_a, error_b)))
    if spread is None:
        spread = max(a.single_frame_std, b.single_frame_std)
    return Comparison(difference=difference, error=combined, spread=spread)


# 方位角分箱的寬度。太窄每一箱的幀數不夠，太寬看不出劣化從哪裡開始。
_AZIMUTH_BIN_DEG = 10.0
# 少於這麼多幀的箱子不報，比例本身不可信。
_MINIMUM_BIN_FRAMES = 15
# 方位角的跨度小於這個值時整段不報，那不是一次掃描而是一個定點。
_MINIMUM_AZIMUTH_SPAN_DEG = 15.0


@dataclass(frozen=True)
class AzimuthBin:
    """一段方位角範圍內的偵測品質。"""

    low: float
    high: float
    frames: int
    rejected: int
    shoulder_rejected: int
    shared_keypoints: float | None

    @property
    def rejection_rate(self) -> float:
        return 0.0 if self.frames == 0 else self.rejected / self.frames


def rejection_by_azimuth(rows: list[dict]) -> list[AzimuthBin]:
    """略過率隨方位角怎麼變。

    這是「雙目模組能推到多大的方位角」的直接量測。限制不在幾何而在遮擋：
    方位角愈大，遠側的肩膀愈容易被身體擋住，而雙肩正是解剖平面的來源。
    幾何上的精度隨方位角變好，所以上限只能實測，不能用算的。

    被略過的幀也記著方位角，所以這個比例算得出來。分開數「肩膀配對錯誤」，
    因為那正是遮擋的徵狀，而手腕腳踝配錯與方位角無關。

    方位角跨度不夠時回傳空的：定點量測的分箱沒有意義。
    """
    seen = [(parse_number(r.get("azimuth_deg", "")), r) for r in rows]
    seen = [(a, r) for a, r in seen if a is not None]
    if not seen:
        return []
    values = [a for a, _ in seen]
    if max(values) - min(values) < _MINIMUM_AZIMUTH_SPAN_DEG:
        return []

    buckets: dict[int, list[dict]] = {}
    for azimuth, row in seen:
        buckets.setdefault(int(azimuth // _AZIMUTH_BIN_DEG), []).append(row)

    out: list[AzimuthBin] = []
    for index in sorted(buckets):
        group = buckets[index]
        if len(group) < _MINIMUM_BIN_FRAMES:
            continue
        rejected = [r for r in group if r.get("usable") != "1"]
        shoulder = [r for r in rejected if "shoulder" in (r.get("reject_reason") or "")]
        shared = [parse_number(r.get("shared_keypoints", "")) for r in group]
        shared = [v for v in shared if v is not None]
        out.append(AzimuthBin(
            low=index * _AZIMUTH_BIN_DEG,
            high=(index + 1) * _AZIMUTH_BIN_DEG,
            frames=len(group),
            rejected=len(rejected),
            shoulder_rejected=len(shoulder),
            shared_keypoints=float(np.mean(shared)) if shared else None,
        ))
    return out


# 前作 2D θ_CA 與 3D θ_CA 的比較（說明書表4）。
# 兩邊都用原始角度，不用扣基準的：前作公式沒有基準可扣，扣了就不是同一個量。
# 只取 usable 的幀，讓分母與其他角度的統計一致。
_LEGACY_BIN_DEG = _AZIMUTH_BIN_DEG
_MINIMUM_LEGACY_FRAMES = _MINIMUM_BIN_FRAMES


@dataclass(frozen=True)
class Legacy2DSummary:
    """一批幀上，前作 2D θ_CA 與 3D θ_CA 的平均與差。"""

    frames: int
    azimuth_deg: float      # 這些幀的平均方位角，**實際算出來的**，不是目標值
    theta_3d_deg: float
    theta_2d_deg: float

    @property
    def difference_deg(self) -> float:
        """2D − 3D。正是 2D 高估。"""
        return self.theta_2d_deg - self.theta_3d_deg


@dataclass(frozen=True)
class Legacy2DBin:
    """一段方位角範圍內的 2D 與 3D 比較。"""

    low: float
    high: float
    stats: Legacy2DSummary


def legacy_2d_pairs(rows: list[dict]) -> list[tuple[float, float, float]]:
    """可用幀裡 (方位角, 3D θ_CA, 2D θ_CA) 三者齊全的那些。

    缺任何一個就整幀不收，不補值。舊檔沒有像素欄時回傳空的。
    """
    pairs = []
    for row in rows:
        if row.get("usable") != "1":
            continue
        azimuth = parse_number(row.get("azimuth_deg", ""))
        theta_3d = parse_number(row.get("theta_ca_deg", ""))
        legacy = theta_ca_2d_from_row(row)
        if azimuth is None or theta_3d is None or legacy is None:
            continue
        pairs.append((azimuth, theta_3d, legacy[0]))
    return pairs


def legacy_sym_pairs(rows: list[dict]) -> list[tuple[float, float, float]]:
    """可用幀裡 (方位角, 3D θ_sym 原始, 2D 肩線傾斜角) 三者齊全的那些。

    2D 與 3D 要同一幀都有值才收，缺任何一個整幀不收。舊檔沒有像素欄時回傳空的。
    """
    pairs = []
    for row in rows:
        if row.get("usable") != "1":
            continue
        azimuth = parse_number(row.get("azimuth_deg", ""))
        theta_3d = parse_number(row.get("theta_sym_deg", ""))
        theta_2d = theta_sym_2d_from_row(row)
        if azimuth is None or theta_3d is None or theta_2d is None:
            continue
        pairs.append((azimuth, theta_3d, theta_2d))
    return pairs


def summarise_legacy_pairs(pairs: list) -> Legacy2DSummary | None:
    if not pairs:
        return None
    a = np.array(pairs, dtype=float)
    return Legacy2DSummary(
        frames=len(pairs),
        azimuth_deg=float(a[:, 0].mean()),
        theta_3d_deg=float(a[:, 1].mean()),
        theta_2d_deg=float(a[:, 2].mean()),
    )


def legacy_2d_by_azimuth(pairs: list) -> list[Legacy2DBin]:
    """按實際方位角分箱（10° 一箱，少於 15 幀的箱不報）。

    與 `rejection_by_azimuth` 不同，這裡**不要求方位角有跨度**：表4 每一段是定點量測，
    一段只落在一兩個箱裡才是預期的樣子。
    """
    # 90° 是合法的端點（正側面），歸進最後一箱 80~90°，不另開一個 90~100°。
    last = int(90.0 // _LEGACY_BIN_DEG) - 1
    buckets: dict[int, list] = {}
    for pair in pairs:
        buckets.setdefault(min(int(pair[0] // _LEGACY_BIN_DEG), last), []).append(pair)
    out = []
    for index in sorted(buckets):
        group = buckets[index]
        if len(group) < _MINIMUM_LEGACY_FRAMES:
            continue
        out.append(Legacy2DBin(
            low=index * _LEGACY_BIN_DEG,
            high=(index + 1) * _LEGACY_BIN_DEG,
            stats=summarise_legacy_pairs(group),
        ))
    return out
