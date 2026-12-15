"""把一幀畫成看得懂的畫面。

這裡吃 cv2 但不開視窗，所以測起來不需要顯示器：每個函式都吃一張 numpy 畫布，
斷言看的是像素。

版面是左右眼並排，下面接一條獨立的面板帶。面板不疊在影像上：兩眼各佔一半之後
沒有空位，疊上去會蓋在受試者頭上。

**先縮放再繪製。** 座標跟著縮放比一起換算，畫的像素少四分之三，而且省掉
`frame.copy()`：`cv2.resize` 本來就會配一塊新的。

繪製不得改到傳進來的畫面。`frames[0]` 接著會交給 `Snapshots.maybe_save`，
就地畫下去會把即時疊圖混進事後查證用的證據。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np

from geometry.judgement import Posture
from geometry.study import TURN_LIMIT_DEG
from pose.topology import COCO18_KEYPOINT_NAMES, COCO18_LIMBS, keypoint_index

from .text import TextItem, TextPainter

# BGR。
SKELETON = (150, 150, 150)
GUIDE = (90, 90, 90)
EDGE = (0, 165, 255)        # 橘：關鍵點貼在畫面邊緣
MISPAIRED = (60, 60, 235)   # 紅：左右配對錯了
DIM = (190, 190, 190)
# 未知刻意不是灰的：判定那一段用這裡的顏色畫，而骨架也是灰的，兩者撞色的話
# 整張圖只剩一種顏色，連現在在判哪一段都看不出來。未知正是最需要看清楚的狀態。
STATE_COLOURS = {
    Posture.OK: (90, 205, 90),
    Posture.OVER: (60, 60, 235),
    Posture.UNKNOWN: (245, 245, 245),
}
# 每一條線先描一圈深色再畫本體。辦公室的背景同時有白牆與黑螢幕，單一顏色
# 一定會在其中一種背景上消失，描邊之後兩種都看得見。
HALO = (20, 20, 20)
# monitor 的階段。用字串當鍵而不是 import Mode：疊圖不該相依於流程。
# 少一個的話面板會直接印中文，退回英文時就變成一排問號，所以有測試盯著。
MODE_WORDS = {
    "待命": ("[C] 取基準", "[C] Zero"),
    "倒數": ("請坐正，倒數", "Sit up, starting in"),
    "取基準": ("取基準中，請保持不動", "Zeroing, hold still"),
    "監測": ("", ""),
}
STATE_WORDS = {
    Posture.OK: ("正常", "OK"),
    Posture.OVER: ("超標", "OVER"),
    Posture.UNKNOWN: ("未知", "UNKNOWN"),
}

# 面板、終端機、文件與報告一律用 θ_CA、θ_sym、肩部垂直位移。
#
# 先前面板刻意用白話（頭前傾、肩膀高低、肩膀下沉），理由是站在旁邊看畫面的人
# 不必先知道 θ_CA 是什麼。2026-10-08 改掉：報告書用的是 θ_CA，而畫面截圖會
# 進報告，兩套名字並存的話讀報告的人得自己對應，那個成本比學一次符號高。
#
# 沒有中日韓字型時整個面板退回英文，而 θ 不是 ASCII,英文那一側寫
# theta_CA、theta_sym，不要直接塞 θ，否則退回模式會變成一排問號。
# 底線而不是固定值。列數會變（警告列只在有警告時出現），寫死的話超出的那一列
# 會被裁掉半個字，而被裁掉的正好是只在出事時才出現的那一列。
PANEL_PAD = 10
ROW_GAP = 8
STATE_SIZE = 34
TEXT_SIZE = 20
MIN_WIDTH = 640
# 數值那兩列畫成表格：每格上面一行小字標題、下面一行數值，欄位上下對齊。
# 欄寬照每格「最寬會長成什麼樣」（`Cell.reserve`）量，不照這一幀的數字量，
# 所以 2.3 變成 19.6、或量不到變成 — 的時候，後面的欄一格都不動。
LABEL_SIZE = 16
LABEL_GAP = 3
VALUE_SIZE = 22
CELL_GAP = 18
SIDE = 14
LABEL_COLOUR = (150, 150, 150)
VALUE_COLOUR = (235, 235, 235)
GRID_ROW = LABEL_SIZE + LABEL_GAP + VALUE_SIZE
# 面板高度的下限。引導預覽與量測面板共用同一個高度（見 `shared_height`），
# study 從倒數切到量測時視窗才不會忽高忽矮；1280 寬時兩者都剛好是這麼高。
PANEL_HEIGHT = 150
# 引導預覽：指示文字置左，倒數秒數放大放右邊。指示一律預留 PREVIEW_LINES 行，
# 句子長短不同時版面不動。
PREVIEW_SIZE = 23
PREVIEW_GAP = 9
PREVIEW_LINES = 3
PREVIEW_COLOUR = (240, 240, 240)
COUNT_SIZE = 56
GO = (90, 205, 90)
PANEL_BG = (28, 28, 28)
# 狀態詞放在實心的圓角標籤裡、白字，面板最上緣再一條同色的線，截圖縮小也一眼
# 看得出判定。標籤寬度照最寬的狀態詞量，判定一變標籤大小與後面的表格都不動。
#
# 配色是 2026-12-15 用實機快照比過幾組之後使用者選的：直接拿 STATE_COLOURS 當底色
# 的話「未知」是一塊亮白，在深色面板上比「超標」還搶眼；整組調暗又太沉。最後是
# 綠、紅取中等亮度，「未知」與「單幀量測」用兩階灰，只有超標的紅最顯眼。
# 這組只用在標籤與上緣線；骨架上的判定線段照舊用 STATE_COLOURS。
BADGE_COLOURS = {                       # BGR：(底色, 字色)
    Posture.OK: ((71, 160, 67), (250, 250, 250)),
    Posture.OVER: ((53, 57, 229), (250, 250, 250)),
    Posture.UNKNOWN: ((120, 120, 120), (250, 250, 250)),
}
SINGLE_FRAME_BADGE = ((88, 88, 88), (225, 225, 225))
BADGE_PAD = 14          # 字到標籤左右邊緣
BADGE_ABOVE = 5         # 標籤上緣在字框上方多少
BADGE_BELOW = 10        # 標籤下緣在字框下方多少（字框下面還有降部，留多一點）
BADGE_RADIUS = 8
TOP_STRIP = 3
# 轉身超過這麼多度就標出來。基準與量測之間受試者轉了身，扣基準就不再有意義，
# 而 2026-09-29 那次是事後才發現的。
TURNED_LIMIT_DEG = TURN_LIMIT_DEG

# 略過原因轉成短標。沒有字型時整個面板靠英文，而原因字串全是中文。
_REASON_TAGS = (
    ("垂直視差", "MISPAIR"),
    ("配對接反", "SWAPPED"),
    ("畫面邊緣", "EDGE"),
    ("沒有偵測到人", "NO PERSON"),
    ("共同關鍵點", "FEW POINTS"),
    ("沒有可用的耳朵或肩膀深度", "NO DEPTH"),
    ("深度", "DEPTH"),
    ("讀取相機影格失敗", "NO FRAME"),
)


def reason_tag(reason: str | None) -> str:
    """略過原因的英文短標。認不出來的回傳 SKIP 而不是猜。"""
    if reason is None:
        return ""
    for needle, tag in _REASON_TAGS:
        if needle in reason:
            return tag
    return "SKIP"


def _point(points: np.ndarray, index: int, scale: float):
    x, y = points[index]
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    # NaN 轉 int 會變成一個極大的整數，cv2 會拿它畫一條穿過整張圖的線。
    return int(round(x * scale)), int(round(y * scale))


def _stroke(canvas, pa, pb, colour, thickness: int) -> None:
    """描邊再畫線。"""
    cv2.line(canvas, pa, pb, HALO, thickness + 3, cv2.LINE_AA)
    cv2.line(canvas, pa, pb, colour, thickness, cv2.LINE_AA)


def draw_bones(canvas, keypoints, scale: float, colour=SKELETON, thickness: int = 3) -> None:
    """灰色骨架。任一端沒偵測到的那條線就不畫。"""
    if keypoints is None:
        return
    for a, b in COCO18_LIMBS:
        pa = _point(keypoints.points, a, scale)
        pb = _point(keypoints.points, b, scale)
        if pa is None or pb is None:
            continue
        _stroke(canvas, pa, pb, colour, thickness)


def draw_segment(canvas, keypoints, name_a: str, name_b: str, scale: float,
                 colour, thickness: int = 4) -> bool:
    """量角度用的那一段，用判定顏色加粗。畫得出來回傳 True。

    耳朵到肩膀與左右肩之間刻意不在 COCO18_LIMBS 裡：那不是肢體，是判定的依據，
    混進灰色骨架就看不出哪一段才是現在在判的東西。
    """
    if keypoints is None:
        return False
    pa = _point(keypoints.points, keypoint_index(name_a), scale)
    pb = _point(keypoints.points, keypoint_index(name_b), scale)
    if pa is None or pb is None:
        return False
    _stroke(canvas, pa, pb, colour, thickness)
    return True


def draw_keypoints(canvas, keypoints, scale: float,
                   edge: tuple[str, ...] = (), mispaired: tuple[str, ...] = ()) -> None:
    """全部的點畫小圓，貼邊的標橘、配錯的標紅。

    同時貼邊又配錯時固定標成配錯的紅色。順序寫死是為了讓測試不必依賴繪製順序；
    挑紅色是因為配對錯誤比貼邊少見也嚴重，那一幀的角度是錯的而不是缺的。
    """
    if keypoints is None:
        return
    for i, name in enumerate(COCO18_KEYPOINT_NAMES):
        p = _point(keypoints.points, i, scale)
        if p is None:
            continue
        if name in mispaired:
            cv2.circle(canvas, p, 7, MISPAIRED, 2, cv2.LINE_AA)
        elif name in edge:
            cv2.circle(canvas, p, 7, EDGE, 2, cv2.LINE_AA)
        cv2.circle(canvas, p, 2, SKELETON, -1, cv2.LINE_AA)


def draw_epipolar_guides(canvas, left, right, names, scale: float,
                         mispaired: tuple[str, ...] = ()) -> None:
    """在左眼每個角度關鍵點的高度畫一條橫跨兩眼的細線。

    判別配對錯誤靠的是垂直視差，而並排的版面讓水平方向好比、垂直方向難比，
    正好是相反的軸。有了這條線，右眼那個點有沒有落在線上一眼就看得出來，
    「right_shoulder 垂直視差 43.3px」不再只是一個數字。
    """
    if left is None:
        return
    for name in names:
        p = _point(left.points, keypoint_index(name), scale)
        if p is None:
            continue
        colour = MISPAIRED if name in mispaired else GUIDE
        cv2.line(canvas, (0, p[1]), (canvas.shape[1] - 1, p[1]), colour, 1, cv2.LINE_AA)


def _fmt(value: float | None, digits: int = 1, suffix: str = "",
         signed: bool = False) -> str:
    """數字排成字串。量不到寫破折號，不寫 0，0 是合法的角度。

    中英文共用同一個寫法：數字與單位本來就一樣，而 ° 與破折號 Hershey 都畫
    得出來。畫不出來的機器上由 `TextPainter` 換成 ASCII 寫法,那是算繪器的事，
    不是排版的事。先前這裡自己回傳一組（中文, 英文），於是同一個數字有兩種
    寫法，換台機器截圖就對不起來。

    正負號與單位是兩件事，所以分成兩個參數。先前用「後綴是不是 °」兼差決定
    要不要印正號，於是想印一個沒有單位的帶號數字就做不到,而 θ_CA 那一格的
    單位只該出現在最後面（`+19.6 ± 0.8°`），不是每個數字後面都掛一個。
    """
    if value is None:
        return "—"
    sign = "+" if signed else ""
    return f"{value:{sign}.{digits}f}{suffix}"


def _wrap(text: str, ascii_text: str, painter: TextPainter, size: int,
          limit: int) -> list[str]:
    """照實際畫出來的寬度折行：中文逐字，英文逐詞。

    先前照字數折（中文 26 字、英文 42 字），1280 寬時只用到左半邊，而中英文折出
    來的行數不同，中文那邊還多一列空白。行首的標點併回上一行的行尾。
    """
    picked = painter.picked(text, ascii_text)
    chinese = " " not in picked.strip()
    units = list(picked) if chinese else picked.split()
    joiner = "" if chinese else " "
    lines: list[str] = []
    line = ""
    for unit in units:
        candidate = f"{line}{joiner}{unit}" if line else unit
        if line and painter.width(candidate, candidate, size) > limit:
            lines.append(line)
            line = unit
        else:
            line = candidate
    if line:
        lines.append(line)
    tidy: list[str] = []
    for line in lines:
        while tidy and line and line[0] in "，。、：；！？」）":
            tidy[-1] += line[0]
            line = line[1:]
        if line:
            tidy.append(line)
    return tidy


@dataclass(frozen=True)
class Cell:
    """面板表格的一格：標題、數值，以及這一格最寬會長成什麼樣。

    `reserve` 只用來量欄寬，不會畫出來。拿這一幀的數值量的話，數字位數一變、
    或量不到變成破折號，後面的欄就整排左右跳。
    """

    label: tuple[str, str]
    value: str
    reserve: str
    alarm: bool = False

    def text(self, lang: int) -> str:
        return f"{self.label[lang]} {self.value}"


def _widest(text: str) -> str:
    """把數字換成 0，量欄寬用。0 不是每套字型最寬的數字，但數字多半等寬。"""
    return re.sub(r"\d", "0", text)


def metric_cells(view) -> tuple[list[Cell], list[Cell]]:
    """數值表格的兩組：角度一組、量測情境一組。每組自己從新的一行開始。"""
    # 沒有平均值就退回單幀值。once 只量一幀，視窗結構上永遠是空的，而角度本身
    # 量到了，印破折號等於把手上的數字丟掉。
    ca_value = view.theta_ca_mean_deg
    if ca_value is None:
        ca_value = view.theta_ca_instant_deg
    sym_value = view.theta_sym_mean_deg
    if sym_value is None:
        sym_value = view.theta_sym_instant_deg
    # θ_CA 那一格的單位只在最後面出現一次：`+19.6 ± 0.8°`。
    ca = _fmt(ca_value, 1, signed=True)
    ca_err = _fmt(view.theta_ca_error_deg, 1, "°")

    # 誤差與角度同一格：分成兩格的話視窗還沒填滿時那一格不存在，後面全部位移。
    angles = [
        Cell(("θ_{CA}", "θ_{CA}"), f"{ca} ± {ca_err}", "+00.0 ± 0.0°"),
        Cell(("θ_{SYM}", "θ_{SYM}"), _fmt(sym_value, 1, "°", signed=True), "+00.0°"),
    ]

    # θ_KA 只有「這一段會有值」的時候才有這一格：基準有 θ_KA、或沒有基準而這一幀
    # 量到了。基準有 θ_KA 時它整段都在，量不到就印 —，位子不動。基準沒有這一項
    # 時整段都不會有值，不畫，這跟逐幀在變不同。
    ka_value = view.theta_ka_mean_deg
    if ka_value is None:
        ka_value = view.theta_ka_instant_deg
    if (view.theta_ka_offset_deg is not None or view.theta_ka_mean_deg is not None
            or view.theta_ka_instant_deg is not None):
        angles.append(Cell(("θ_{KA}", "θ_{KA}"),
                           _fmt(ka_value, 1, "°", signed=True), "+00.0°"))

    over_drop = (view.drop_mm is not None and view.drop_threshold_mm is not None
                 and view.drop_mm > view.drop_threshold_mm)
    drop = _fmt(None if view.drop_mm is None else max(0.0, view.drop_mm), 0, "mm")
    angles.append(Cell(("肩部垂直位移", "Shoulder drop"), drop, "000mm", over_drop))

    over_turned = (view.turned_deg is not None
                   and abs(view.turned_deg) > TURNED_LIMIT_DEG)
    context = [
        Cell(("距離", "Distance"), _fmt(view.distance_mm, 0, "mm"), "0000mm"),
        Cell(("轉身", "Rotation"), _fmt(view.turned_deg, 0, "°", signed=True),
             "+00°", over_turned),
    ]
    # 畫面上的角度是扣掉基準之後的值，所以零點本身不印的話，歸零有沒有生效、
    # 扣掉的是多少，站在旁邊的人完全看不出來。前作把 Raw 與 Off 一直印著。
    # 有沒有基準整段不會變，所以這一格可以不存在。
    if view.theta_ca_offset_deg is not None:
        context.append(Cell(("零點", "Baseline"),
                            _fmt(view.theta_ca_offset_deg, 1, "°", signed=True),
                            "+00.0°"))
    # 視窗的進度只有在平均得起來的時候才有意義。once 的「0/1 幀」看起來像一幀
    # 都沒量到，實際上那一幀好好的，只是沒有視窗可以填。
    if view.judging:
        size = _widest(str(view.window_size))
        context.append(Cell(("視窗", "Window"),
                            f"{view.window_count}/{view.window_size}",
                            f"{size}/{size}"))
    if view.remaining_s is not None:
        context.append(Cell(("剩餘", "Left"), f"{max(0.0, view.remaining_s):.0f}s",
                            "000s"))
    return angles, context


def _state_cell(view) -> tuple:
    # once 只量一幀、沒有基準也沒有視窗，判定在那裡結構上不可能成立，印一個
    # 大大的「未知」會讓人以為是姿勢看不出來，實際上是這個模式根本不判。
    word_zh, word_en = (STATE_WORDS[view.state] if view.judging
                        else ("單幀量測", "Single frame"))
    word_colour = STATE_COLOURS[view.state] if view.judging else DIM
    return (word_zh, word_en, word_colour, STATE_SIZE, True)


def _action_row(view) -> list[tuple]:
    """要人當場做一件事的話擺在最後一列，後面沒有東西，所以它出現與消失都不會
    把別的欄位推走。"""
    fourth: list[tuple] = []
    if view.mode:
        zh, en = MODE_WORDS.get(view.mode, (view.mode, view.mode))
        if zh:
            if view.phase_remaining_s is not None:
                zh += f" {max(0.0, view.phase_remaining_s):.0f}s"
                en += f" {max(0.0, view.phase_remaining_s):.0f}s"
            fourth.append((zh, en, (90, 205, 90), TEXT_SIZE, True))
    # 每個按鍵各自一段，視窗窄時才能在按鍵之間換行，而不是整串超出右邊。
    fourth.extend((zh, en, DIM, TEXT_SIZE, False) for zh, en in view.keys)
    if (view.turned_deg is not None and abs(view.turned_deg) > TURNED_LIMIT_DEG):
        fourth.append(("請轉回正面", "FACE FRONT", MISPAIRED, TEXT_SIZE, True))
    return fourth


def _preview_rows(view) -> list[list[tuple]]:
    """引導預覽寫了什麼。怎麼擺見 `_preview_layout`。"""
    instruction = view.instruction or ("量測預覽", "Measurement preview")
    rows = [[(instruction[0], instruction[1], PREVIEW_COLOUR, PREVIEW_SIZE, False)]]
    if view.remaining_s is not None:
        left = f"{max(0.0, view.remaining_s):.0f}s"
        rows.append([(left, left, GO, COUNT_SIZE, True)])
    rows.append(_preview_footer(view))
    return rows


def _preview_footer(view) -> list[tuple]:
    """最下面一列與量測面板同一個樣式：綠色的狀態，接著灰色的按鍵。"""
    footer = [("量測預覽", "Measurement preview", GO, TEXT_SIZE, True)]
    footer.extend((zh, en, DIM, TEXT_SIZE, False) for zh, en in view.keys)
    return footer


def panel_rows(view) -> list[list[tuple]]:
    """面板每一列的內容：(中文, 英文, 顏色, 字級, 粗體)。

    這是面板「寫了什麼」的清單，測試用它斷言內容；實際怎麼擺由 `panel_layout`
    決定，數值那兩列在那裡會畫成標題在上、數值在下的表格。

    **版面固定。** 欄位永遠都在，量不到印破折號而不是整欄消失；字級全場統一，
    只有最上面的狀態詞比較大，而它一定在。超標靠顏色講，不靠放大。

    先前警告超標時放大到狀態詞的級數、而且只在超標時才出現，結果是同一個視窗
    在受試者眼前忽大忽小、欄位忽有忽無，每次變化後面的東西全部跟著位移。前作
    的面板從頭到尾就是固定幾行，變的只有數值與顏色，那才看得住。

    只有「整段跑完都不會變」的欄位可以不存在：沒給秒數就沒有剩餘秒數、不判定
    就沒有視窗進度。逐幀會變的一律留著位子。
    """
    if not view.show_metrics:
        return _preview_rows(view)

    def row(cells):
        return [(c.text(0), c.text(1), MISPAIRED if c.alarm else DIM,
                 TEXT_SIZE, c.alarm) for c in cells]

    angles, context = metric_cells(view)
    rows = [[_state_cell(view)], row(angles), row(context)]
    action = _action_row(view)
    if action:
        rows.append(action)
    return rows


def _flow(items, row, y, width, painter) -> int:
    """一列字由左往右排，超出寬度就換行。回傳排完之後的 y。

    換不換行只看視窗寬度與字串，同一段量測裡不會逐幀變。
    """
    x = SIDE
    height = 0
    for text, ascii_text, colour, size, bold in row:
        if not painter.picked(text, ascii_text).strip():
            continue
        w = painter.width(text, ascii_text, size, bold)
        if x > SIDE and x + w > width - SIDE:
            y += height + ROW_GAP
            x, height = SIDE, 0
        items.append(TextItem(x=x, y=y, text=text, ascii_text=ascii_text,
                              colour=colour, size=size, bold=bold))
        x += w + 22
        height = max(height, size)
    return y + height + ROW_GAP if height else y


def _footer(row, width: int, painter) -> tuple[list[TextItem], int]:
    """最下面那一列。先在 y=0 排好，量出高度，再整列往下移到面板底部。"""
    items: list[TextItem] = []
    end = _flow(items, row, 0, width, painter)
    used = end - ROW_GAP if end else 0
    return items, used


def _place_footer(items, footer, used, height) -> list[TextItem]:
    top = height - PANEL_PAD - used
    return items + [replace(item, y=item.y + top) for item in footer]


@dataclass(frozen=True)
class Badge:
    """狀態詞後面那塊標籤：左上角、右下角、底色與字色。"""

    x0: int
    y0: int
    x1: int
    y1: int
    fill: tuple[int, int, int]
    text: tuple[int, int, int]


def badge_colours(view) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """這一幀標籤的（底色, 字色）。"""
    return BADGE_COLOURS[view.state] if view.judging else SINGLE_FRAME_BADGE


def _metric_layout(view, width: int, painter):
    """量測面板。回傳（上半部、最下面一列、最下面一列的高度、至少要多高、標籤）。

    數值畫成表格：欄寬一律相同，取所有格子裡最寬的那一格（標題或 `reserve`），
    兩組各自換行，所以上下兩列的欄位對齊。寬的視窗狀態詞放在表格左邊；放不下
    就移到表格上面，欄數也跟著減少，而不是把最後一欄裁掉（2026-12-15 前 640px
    時「37s left」只剩半截）。
    """
    items: list[TextItem] = []
    angles, context = metric_cells(view)
    groups = [g for g in (angles, context) if g]
    column = max(
        max(painter.width(*c.label, LABEL_SIZE, False),
            painter.width(c.reserve, c.reserve, VALUE_SIZE, True))
        for g in groups for c in g) + CELL_GAP
    widest_group = max(len(g) for g in groups)

    state = _state_cell(view)
    # 狀態詞那一塊的寬度照「所有可能的狀態詞」量，判定一變表格不會跟著左右移。
    words = list(STATE_WORDS.values()) + [("單幀量測", "Single frame")]
    word_width = max(painter.width(zh, en, STATE_SIZE, True) for zh, en in words)
    badge_width = word_width + 2 * BADGE_PAD
    state_width = badge_width + 18

    usable = width - 2 * SIDE
    beside = state_width + widest_group * column <= usable
    grid_x = SIDE + state_width if beside else SIDE
    grid_width = width - SIDE - grid_x
    per_line = max(1, min(widest_group, grid_width // column))
    # 欄數確定之後把多出來的寬度平均分給每一欄，表格才會鋪滿而不是擠在左邊。
    column = max(column, grid_width // per_line)

    lines = [g[i:i + per_line] for g in groups for i in range(0, len(g), per_line)]
    grid_height = len(lines) * (GRID_ROW + ROW_GAP) - ROW_GAP

    y = PANEL_PAD
    if beside:
        word_y = y + (grid_height - STATE_SIZE) // 2
    else:
        # 標籤比字框高，放在表格上面時下面要讓出標籤多出來的那一截。
        word_y = y + BADGE_ABOVE
        y = word_y + STATE_SIZE + BADGE_BELOW + ROW_GAP
    word = painter.width(state[0], state[1], STATE_SIZE, True)
    fill, ink = badge_colours(view)
    items.append(TextItem(x=SIDE + (badge_width - word) // 2, y=word_y,
                          text=state[0], ascii_text=state[1], colour=ink,
                          size=STATE_SIZE, bold=True))
    badge = Badge(SIDE, word_y - BADGE_ABOVE, SIDE + badge_width,
                  word_y + STATE_SIZE + BADGE_BELOW, fill, ink)

    for line in lines:
        for index, cell in enumerate(line):
            x = grid_x + index * column
            items.append(TextItem(x=x, y=y, text=cell.label[0], ascii_text=cell.label[1],
                                  colour=LABEL_COLOUR, size=LABEL_SIZE))
            items.append(TextItem(x=x, y=y + LABEL_SIZE + LABEL_GAP, text=cell.value,
                                  ascii_text=cell.value,
                                  colour=MISPAIRED if cell.alarm else VALUE_COLOUR,
                                  size=VALUE_SIZE, bold=cell.alarm))
        y += GRID_ROW + ROW_GAP

    footer, used = _footer(_action_row(view), width, painter)
    needed = y + used + PANEL_PAD if used else y - ROW_GAP + PANEL_PAD
    return items, footer, used, needed, badge


def _preview_layout(view, width: int, painter):
    """引導預覽。指示文字置左，倒數秒數放大放右邊，最下面一列與量測面板相同。

    右邊那一塊不管有沒有秒數都留著：等操作者按鍵時沒有秒數，倒數時有，留不留
    的話指示文字會在兩個階段之間重新折行。
    """
    items: list[TextItem] = []
    instruction = view.instruction or ("量測預覽", "Measurement preview")
    count_width = painter.width("00s", "00s", COUNT_SIZE, True) + 24
    limit = width - 2 * SIDE - count_width - 16
    lines = _wrap(*instruction, painter, PREVIEW_SIZE, limit)
    y = PANEL_PAD
    for line in lines:
        items.append(TextItem(x=SIDE, y=y, text=line, ascii_text=line,
                              colour=PREVIEW_COLOUR, size=PREVIEW_SIZE))
        y += PREVIEW_SIZE + PREVIEW_GAP
    step = PREVIEW_SIZE + PREVIEW_GAP
    area = max(PREVIEW_LINES, len(lines)) * step - PREVIEW_GAP
    if view.remaining_s is not None:
        left = f"{max(0.0, view.remaining_s):.0f}s"
        # 對齊預留的那幾行的正中間，不是實際行數的中間，句子長短不同時秒數才不跳。
        # 往上挪 6px 是因為字框上緣留了空白，照字框置中看起來偏低。
        middle = PANEL_PAD + (PREVIEW_LINES * step - PREVIEW_GAP) // 2
        items.append(TextItem(
            x=width - SIDE - painter.width(left, left, COUNT_SIZE, True),
            y=max(PANEL_PAD, middle - COUNT_SIZE // 2 - 6),
            text=left, ascii_text=left, colour=GO, size=COUNT_SIZE, bold=True))
    footer, used = _footer(_preview_footer(view), width, painter)
    needed = PANEL_PAD + area + 2 * ROW_GAP + used + PANEL_PAD
    # 引導預覽不判定，所以沒有狀態標籤，也沒有頂端色線。
    return items, footer, used, needed, None


@lru_cache(maxsize=16)
def shared_height(width: int, painter: TextPainter) -> int:
    """這個寬度下，引導預覽與量測面板共用的高度。

    兩種面板高度不同的話，study 從倒數切到量測時視窗會突然變矮。取「欄位最多的
    量測面板」與「三行指示的預覽」兩者較高的那個；欄位比較少的面板補到這個高度，
    多出來的空間留在內容與最下面一列之間。只跟寬度與字型有關，同一段量測裡不變。
    """
    from .live_view import LiveView

    blank = np.zeros((1, 1, 3), dtype=np.uint8)
    keys = (("[C] 重新歸零", "[C] Zero"), ("[Q] 離開", "[Q] Quit"))
    fullest = LiveView(left_bgr=blank, right_bgr=None, left=None, right=None,
                       theta_ka_offset_deg=0.0, theta_ca_offset_deg=0.0,
                       remaining_s=0.0, window_size=30, turned_deg=99.0,
                       mode="倒數", phase_remaining_s=10.0, keys=keys)
    preview = LiveView.preview(frames=(blank, None), instruction=("", ""),
                               remaining_s=0.0, keys=keys)
    return max(PANEL_HEIGHT,
               _metric_layout(fullest, width, painter)[3],
               _preview_layout(preview, width, painter)[3])


def panel_badge(view, width: int, painter: TextPainter) -> Badge | None:
    """狀態標籤的位置與顏色。引導預覽沒有。"""
    return _metric_layout(view, width, painter)[4] if view.show_metrics else None


def panel_layout(view, width: int, painter: TextPainter) -> tuple[list[TextItem], int]:
    """面板上每段字的位置，以及面板要多高。

    最下面一列（動作提示、按鍵）一律貼著面板底部，所以引導預覽與量測面板切換時
    只有上半部的內容在換。內容放不下時面板照樣長高，不裁字。
    """
    layout = _metric_layout if view.show_metrics else _preview_layout
    items, footer, used, needed, _ = layout(view, width, painter)
    height = max(shared_height(width, painter), needed)
    return _place_footer(items, footer, used, height), height


def _rounded(band, x0: int, y0: int, x1: int, y1: int, radius: int, colour) -> None:
    """實心圓角矩形。cv2 沒有現成的，用兩個矩形加四個圓拼。"""
    cv2.rectangle(band, (x0 + radius, y0), (x1 - radius, y1), colour, -1)
    cv2.rectangle(band, (x0, y0 + radius), (x1, y1 - radius), colour, -1)
    for cx, cy in ((x0 + radius, y0 + radius), (x1 - radius, y0 + radius),
                   (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)):
        cv2.circle(band, (cx, cy), radius, colour, -1, cv2.LINE_AA)


def draw_badge(band, badge: Badge, width: int) -> None:
    """實心標籤，以及面板最上緣同色的線。"""
    cv2.rectangle(band, (0, 0), (width - 1, TOP_STRIP - 1), badge.fill, -1)
    _rounded(band, badge.x0, badge.y0, badge.x1, badge.y1, BADGE_RADIUS, badge.fill)


def panel_height(view, width: int = 1280, painter: TextPainter | None = None) -> int:
    """這一幀的面板要多高。列數與視窗寬度都會影響，所以不能是常數。"""
    painter = TextPainter() if painter is None else painter
    return panel_layout(view, max(MIN_WIDTH, int(width)), painter)[1]


def render_panel(view, width: int, painter: TextPainter) -> np.ndarray:
    """面板那一條帶子。"""
    items, height = panel_layout(view, width, painter)
    band = np.zeros((height, width, 3), dtype=np.uint8)
    band[:, :] = PANEL_BG
    badge = panel_badge(view, width, painter)
    if badge is not None:
        draw_badge(band, badge, width)
    painter.paint(band, items)
    return band


def compose(view, width: int = 1280, painter: TextPainter | None = None,
            eyes: str = "both") -> np.ndarray:
    """整個視窗的畫面。"""
    painter = TextPainter() if painter is None else painter
    width = max(MIN_WIDTH, int(width))

    sources = [(view.left_bgr, view.left, view.edge_left)]
    if eyes == "both" and view.right_bgr is not None:
        sources.append((view.right_bgr, view.right, view.edge_right))

    eye_width = width // len(sources)
    scale = eye_width / view.left_bgr.shape[1]
    eye_height = int(round(view.left_bgr.shape[0] * scale))

    colour = STATE_COLOURS[view.state]
    halves = []
    for frame, keypoints, edge in sources:
        canvas = cv2.resize(frame, (eye_width, eye_height))
        draw_bones(canvas, keypoints, scale)
        if view.theta_ca_side:
            draw_segment(canvas, keypoints, f"{view.theta_ca_side}_ear",
                         f"{view.theta_ca_side}_shoulder", scale, colour)
        draw_segment(canvas, keypoints, "left_shoulder", "right_shoulder", scale, colour)
        draw_keypoints(canvas, keypoints, scale, edge, view.mispaired)
        halves.append(canvas)

    picture = halves[0] if len(halves) == 1 else cv2.hconcat(halves)
    if len(halves) == 2:
        names = ("left_shoulder", "right_shoulder")
        if view.theta_ca_side:
            names = names + (f"{view.theta_ca_side}_ear",)
        draw_epipolar_guides(picture, view.left, view.right, names, scale, view.mispaired)

    # hconcat 之後寬度可能差一兩個像素（整數除法），面板照著它做才接得起來。
    return cv2.vconcat([picture, render_panel(view, picture.shape[1], painter)])


def mark_stale(image: np.ndarray, painter: TextPainter,
               message: str = "沒有資料") -> np.ndarray:
    """在保留的畫面上蓋一條「沒有資料」。

    相機掉線時每次讀取都立刻失敗，視窗會停在最後一張還活著的畫面上。看起來
    正常的凍結畫面是這個專案一再吃虧的那一類，所以寧可難看也要標出來。
    """
    marked = image.copy()
    band = np.zeros((44, marked.shape[1], 3), dtype=np.uint8)
    band[:, :] = (0, 0, 120)
    painter.paint(band, [TextItem(x=14, y=8, text=message, ascii_text="NO DATA",
                                  colour=(255, 255, 255), size=26, bold=True)])
    marked[: band.shape[0], :] = band
    return marked


def label_keypoints(canvas, keypoints, scale: float = 1.0) -> None:
    """每個點標上名字。存檔的快照用，事後要查是哪一點跑掉。

    即時畫面不用這個：兩眼各佔一半之後，十八個標籤會疊成一團。
    """
    if keypoints is None:
        return
    for i, name in enumerate(COCO18_KEYPOINT_NAMES):
        p = _point(keypoints.points, i, scale)
        if p is None:
            continue
        cv2.putText(canvas, name, (p[0] + 6, p[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, SKELETON, 1, cv2.LINE_AA)
