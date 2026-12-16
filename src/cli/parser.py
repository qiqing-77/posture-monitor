"""`posture.py` 的命令列：每個子指令收哪些選項。

從 `posture.py` 搬出來，那個檔案三千行裡有四百行是這個。與 `main` 分開是為了
測得到：每一個子指令收哪些選項是會出錯的事，2026-10-27 之前 scale 收下了
--display、--precision 這些它根本不看的選項，使用者加了只會以為沒生效。

相機、姿態模型、視窗三組選項寫成 helper，profile-ref 與要開相機的子指令共用，
預設值只有一處。
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _add_camera_args(p: argparse.ArgumentParser) -> None:
    """相機：每一種要開相機的模式都要，scale 也是。"""
    p.add_argument("--calibration", type=Path,
                   default=Path("data/calibration_output/stereo.npz"))
    p.add_argument("--camera", default="auto",
                   help="相機 index，或 auto 自動挑。節點編號會因為重新插拔或"
                        "重開機而移位，auto 會逐一試到讀得出畫面為止")
    p.add_argument("--width", type=int, default=None,
                   help="合併畫面的寬度。不給的話照標定檔要求，"
                        "因為內參綁在解析度上，不符的話深度沒有意義")
    p.add_argument("--height", type=int, default=None,
                   help="合併畫面的高度。同上")
    p.add_argument("--vertical-split", action="store_true")
    p.add_argument("--swap-lr", action="store_true")
    p.add_argument("--discard", type=int, default=5,
                   help="開始量測前先丟掉幾張，讓自動曝光穩定")
    p.add_argument("--save-frames", type=Path, default=None,
                   help="把左右兩眼的畫面存成 png，偵測到的關鍵點疊上去。"
                        "診斷訊息說不出相機到底看到什麼，這個看得出來。"
                        "baseline 與 live 存的是第一張被略過的畫面")


def _add_model_args(p: argparse.ArgumentParser, *, min_confidence_help: str,
                    input_height_help: str, no_subpixel_help: str | None) -> None:
    """姿態模型。profile-ref 與要開相機的模式共用，只有三段說明不同。"""
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--checkpoint", type=Path,
                   default=Path("data/pose_models/checkpoint_iter_370000.pth"))
    p.add_argument("--engine-cache", type=Path,
                   default=Path("data/pose_models/lightweight_openpose_fp16.pth"))
    p.add_argument("--repo-dir", type=Path,
                   default=Path("third_party/lightweight-human-pose-estimation.pytorch"))
    p.add_argument("--min-confidence", type=float, default=0.0, help=min_confidence_help)
    p.add_argument("--input-height", type=int, default=256, help=input_height_help)
    p.add_argument("--no-subpixel", action="store_true", help=no_subpixel_help)


def _add_window_args(p: argparse.ArgumentParser) -> None:
    """視窗。"""
    p.add_argument("--display", action="store_true",
                   help="開一個視窗，畫面疊上骨架與狀態面板。給操作者架設"
                        "與示範用，螢幕要放在受試者視野之外。視窗有焦點時"
                        "按 q 結束這一段，終端機的 Ctrl-C 照常")
    p.add_argument("--display-width", type=int, default=1280,
                   help="視窗寬度。低於 640 會拉回 640，再小面板就看不清")
    p.add_argument("--display-eyes", choices=["both", "left"], default="left",
                   help="left 只畫左眼，受試者佔滿整個寬度；both 左右眼並排，"
                        "配對錯了看得出來，但兩張幾乎一樣，各只剩一半寬")
    p.add_argument("--display-lang", choices=["en", "zh"], default="en",
                   help="面板的語言。en 不需要中日韓字型；zh 要有字型，"
                        "沒有的話照樣退回英文")
    p.add_argument("--font", type=Path, default=None,
                   help="--display-lang zh 時用的中日韓字型。不給的話自動找，"
                        "找不到就改用英文，量測照常")
    p.add_argument("--window", type=int, default=30,
                   help="live 模式的平均視窗幀數。單幀誤差與判定門檻同量級，"
                        "平均N幀把偵測雜訊降到1/√N；30幀約5秒")


def _add_recheck_args(p: argparse.ArgumentParser) -> None:
    """analyse 與 cohort 共用：重算耳肩距要用的標定檔。"""
    p.add_argument("--calibration", type=Path,
                   default=Path("data/calibration_output/stereo.npz"),
                   help="用來從 CSV 的耳、肩像素座標重算耳肩距的標定檔。"
                        "2026-12-16 以前錄的 CSV 沒有擋耳肩距不合理的幀，分析時補擋；"
                        "讀不到這個檔就不補擋，會印出來")


def _add_offline_commands(sub) -> None:
    """不碰相機的子指令：只讀檔，在哪台機器上都跑得動（profile-ref 要載入模型）。"""
    ch = sub.add_parser("cohort", help="把一整批逐幀記錄彙整成報告要的表，不需要相機")
    ch.add_argument("paths", type=Path, nargs="+",
                    help="資料夾或 CSV。資料夾會遞迴找所有 .csv")
    ch.add_argument("--baseline-condition", default="upright",
                    help="當作基準的姿勢名稱，差距是相對它算的")
    ch.add_argument("--condition", default="forward",
                    help="要與基準比較的姿勢名稱")
    ch.add_argument("--out", type=Path, default=None,
                    help="把報告與 CSV 寫到這個資料夾。不給就只印出來。"
                         "要放進報告的表格從 CSV 匯入")
    ch.add_argument("--order-groups", type=Path, default=None,
                    help="順序組別的登記檔（run-plan 自己維護的 data/order_groups.csv）。"
                         "新資料的標頭已經有組別；沒給時會在資料夾的上一層自動找，"
                         "標頭沒有組別的舊檔靠它補")
    ch.add_argument("--subject-groups", type=Path, default=None,
                    help="受試者分組表（CSV，欄位 subject,group），表4 依身高層"
                         "分組報告時用。不給就全部歸未分組")
    _add_recheck_args(ch)

    # analyse 不開相機，所以那些硬體參數對它沒有意義，單獨建 parser。
    ap = sub.add_parser("analyse", help="分析 live 留下的逐幀 CSV，不需要相機")
    ap.add_argument("csv", type=Path, nargs="+",
                    help="一份或多份逐幀記錄。給兩份以上會多印一段對照")
    ap.add_argument("--window", type=int, default=30,
                    help="重播判定時用的移動平均視窗，要與當時的 live 一致")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="重播判定時的遲滯寬度。調這個可以看誤報率有多敏感")
    ap.add_argument("--replay", action="store_true",
                    help="即使 CSV 有 posture 欄也重新判一次，用來換參數比較")
    ap.add_argument("--segments", type=int, default=0,
                    help="把整段切成幾塊各自印統計，用來看漂移。0 是不印")
    ap.add_argument("--out", type=Path, default=None,
                    help="把配對差值、側傾、表4 比值的 CSV 寫到這個資料夾。"
                         "不給就只印出來")
    _add_recheck_args(ap)

    # 外部評分者盲評（說明書表3）。兩個都不開相機。
    rp = sub.add_parser("rating-pack", help="匯出給外部評分者的盲評包，不需要相機")
    rp.add_argument("paths", type=Path, nargs="+",
                    help="受試者資料夾（data/sessions/<subject>）或整個 data/sessions")
    rp.add_argument("--out", type=Path, required=True,
                    help="盲評包的資料夾，要不存在或是空的。底下每位評分者一個資料夾，"
                         "整包交出去也不帶 key")
    rp.add_argument("--key-out", type=Path, default=None,
                    help="key 檔的位置，不能在 --out 裡面。預設是 --out 旁邊的 "
                         "<資料夾名>-key/key.csv")
    rp.add_argument("--raters", required=True,
                    help="評分者代號，逗號分隔，例如 R1,R2。每人一份，順序各自隨機")
    rp.add_argument("--config", type=Path, default=None,
                    help="評分設定檔（JSON）。給了評分表才有評分欄，見文件 10")
    rp.add_argument("--per-segment", type=int, default=0,
                    help="每段最多取幾張快照（平均挑）。0 是全部")
    rp.add_argument("--seed", type=int, default=None,
                    help="亂數種子。不給就用系統亂數，每次匯出都不同")
    rp.add_argument("--allow-overlay", action="store_true",
                    help="沒有原圖（量測時沒加 --snapshot-raw）時改用疊加骨架的快照。"
                         "評分者會看到系統的骨架，盲評的前提打折")

    rt = sub.add_parser("ratings", help="讀回評分，算評分者信度與有效警報，不需要相機")
    rt.add_argument("--key", type=Path, required=True,
                    help="rating-pack 產生的 key 檔（預設在盲評包旁邊的 <資料夾名>-key/key.csv）")
    rt.add_argument("--ratings", type=Path, nargs="*", default=[],
                    help="評分者交回的 CSV 或放它們的資料夾。沒有的話印「沒有評分檔」")
    rt.add_argument("--config", type=Path, required=True,
                    help="匯出時用的同一份評分設定檔")
    rt.add_argument("--sessions", type=Path, default=None,
                    help="逐幀 CSV 的根目錄（data/sessions）。不給就用 key 檔記的路徑")
    rt.add_argument("--out", type=Path, default=None,
                    help="把報告與逐段 CSV 寫到這個資料夾")
    rt.add_argument("--bootstrap", type=int, default=2000,
                    help="信賴區間的 bootstrap 次數")
    _add_recheck_args(rt)

    kp = sub.add_parser("kinovea-pack",
                        help="匯出給 Kinovea 標註者的側傾原圖包，不需要相機")
    kp.add_argument("paths", type=Path, nargs="+",
                    help="受試者資料夾（data/sessions/<subject>）或整個 data/sessions")
    kp.add_argument("--out", type=Path, required=True,
                    help="標註包的資料夾，要不存在或是空的。底下每位標註者一個資料夾，"
                         "整包交出去也不帶 key")
    kp.add_argument("--key-out", type=Path, default=None,
                    help="key 檔的位置，不能在 --out 裡面。預設是 --out 旁邊的 "
                         "<資料夾名>-key/key.csv")
    kp.add_argument("--annotators", default="K1",
                    help="標註者代號，逗號分隔。預設只有一位 K1；多位標同一批圖時，"
                         "匯入時每張取平均")
    kp.add_argument("--per-segment", type=int, default=3,
                    help="每段側傾取幾張快照（平均挑）。預設 3，一位受試者 12 張")
    kp.add_argument("--seed", type=int, default=None,
                    help="亂數種子。不給就用系統亂數，每次匯出都不同")
    kp.add_argument("--allow-overlay", action="store_true",
                    help="沒有原圖（量測時沒加 --snapshot-raw）時改用疊加骨架的快照。"
                         "標註者會看到系統的骨架，盲標的前提打折")

    kn = sub.add_parser("kinovea",
                        help="讀回 Kinovea 標註，對回 3D θ_sym 算相關，不需要相機")
    kn.add_argument("--key", type=Path, required=True,
                    help="kinovea-pack 產生的 key 檔（預設在標註包旁邊的 <資料夾名>-key/key.csv）")
    kn.add_argument("--sheets", type=Path, nargs="*", default=[],
                    help="標註者交回的 rating_sheet.csv 或放它們的資料夾。沒有的話印「沒有標註檔」")
    kn.add_argument("--out", type=Path, default=None,
                    help="把報告與逐張 CSV 寫到這個資料夾")
    kn.add_argument("--bootstrap", type=int, default=None,
                    help="相關係數信賴區間的 bootstrap 次數（受試者至少 5 位才給區間）")
    _add_recheck_args(kn)

    sj = sub.add_parser("subjects",
                        help="列出每位受試者的組別與每一趟做到哪裡，不需要相機")
    sj.add_argument("plan", type=Path, nargs="?", default=Path("plans/selftest.json"),
                    help="計畫檔（JSON）。不給就用 plans/selftest.json")
    sj.add_argument("--out-dir", type=Path, default=Path("data/sessions"),
                    help="受試者資料夾所在的位置，組別登記檔在它的上一層")
    sj.add_argument("--json", action="store_true",
                    help="把受試者進度輸出成 JSON，供桌面控制台讀取")

    # 正側面參考：手機的影片或圖片，要載入姿態模型但不開雙目相機。
    pr = sub.add_parser("profile-ref",
                        help="手機正側 90° 的影片或圖片，算 θ_CA 的獨立參考值，不需要雙目相機")
    pr.add_argument("source", type=Path,
                    help="影片檔，或放圖片（jpg、png）的資料夾，圖片依檔名排序")
    pr.add_argument("--side", choices=["right", "left"], default="right",
                    help="近側。要與雙目那邊用的一側一致")
    pr.add_argument("--windows", default=None,
                    help="時間窗，名稱=起:訖（秒），逗號分隔，例如 upright-8=5:35,"
                         "head-forward-2=50:80。不給就是整段一個時間窗 all")
    pr.add_argument("--stereo-csv", nargs="*", default=[], metavar="NAME=CSV",
                    help="時間窗名稱=雙目那一段的逐幀 CSV，給了就印 3D 減參考")
    pr.add_argument("--plumb", default=None,
                    help="畫面裡鉛垂線的兩個點，x1,y1,x2,y2（上面的點在前，像素）。"
                         "不給就假設手機沒有翻滾")
    pr.add_argument("--facing", choices=["right", "left"], default=None,
                    help="受試者在畫面裡面向哪一邊。不給就由鼻子相對耳朵判斷")
    pr.add_argument("--fps", type=float, default=5.0,
                    help="每秒取樣幾幀。影片會依它抽樣；圖片資料夾每張當作 1/fps 秒")
    pr.add_argument("--out", type=Path, default=None,
                    help="把報告與逐幀 CSV 寫到這個資料夾")
    _add_recheck_args(pr)
    _add_model_args(
        pr,
        min_confidence_help="低於這個信心度的耳或肩不用",
        input_height_help="網路輸入高度。要與雙目量測時一致，才不會把模型設定的差異當成誤差",
        no_subpixel_help=None)


def build_parser() -> argparse.ArgumentParser:
    """建整套 CLI。

    與 `main` 分開是為了測得到。這一百九十行先前整個藏在 `main` 裡，而每一個
    子指令收哪些選項是會出錯的事,2026-10-27 之前 scale 收下了 --display、
    --precision 這些它根本不看的選項，使用者加了只會以為沒生效。
    """
    parser = argparse.ArgumentParser(description="端到端坐姿量測")
    sub = parser.add_subparsers(dest="mode", required=True)

    _add_offline_commands(sub)

    modes = (
        ("once", "量測一次並印出完整診斷"),
        ("live", "持續量測，印移動平均"),
        ("baseline", "請受試者坐正保持不動，取個人基準（θ_offset）"),
        ("study", "一個行程跑完整套實驗流程：取基準，接著逐一量各種姿勢"),
        ("monitor", "一個視窗跑到底：按 c 當場取基準歸零，按 q 離開"),
        ("scale", "拿標定板驗證三角測量的尺度，不需要姿態模型"),
        ("run-plan", "引導模式：照計畫檔連跑一位受試者的所有趟次，每段量完當場檢查"),
        ("preflight", "上機前檢查：程式版本、相機、解析度、關鍵點、垂直視差、距離"),
    )
    for name, help_text in modes:
        p = sub.add_parser(name, help=help_text)
        # 相機：每一種模式都要，scale 也是。
        _add_camera_args(p)

        if name == "scale":
            # 板子的規格要與標定時下的那組一致，不然量出來的「偏差」只是
            # 兩個不同的板子。
            p.add_argument("--squares-x", type=int, default=10,
                           help="ChArUco 板橫向方格數")
            p.add_argument("--squares-y", type=int, default=7,
                           help="ChArUco 板縱向方格數")
            p.add_argument("--square-size-mm", type=float, default=25.0,
                           help="板子方格的實際邊長。拿尺量一次,這個數字"
                                "就是比較的基準，填錯等於驗了個寂寞")
            p.add_argument("--marker-size-mm", type=float, default=18.0)
            p.add_argument("--dictionary", type=str, default="DICT_5X5_100")
            p.add_argument("--legacy-pattern", action="store_true")
            p.add_argument("--frames", type=int, default=10,
                           help="取幾幀。單幀的角點偵測本身有雜訊，而要看的是"
                                "系統性的偏差，多取幾幀比較穩")
            p.add_argument("--tolerance", type=float, default=0.02,
                           help="差距在這個比例以內就算過")
            # scale 到此為止。它不載入姿態模型、不開視窗，那幾十個選項列在
            # --help 裡只會讓人以為 --display 有用。
            continue

        # 姿態模型。
        _add_model_args(
            p,
            min_confidence_help="低於這個信心度的關鍵點不參與三角測量",
            input_height_help="網路輸入高度。調高會直接降低熱圖的量化誤差（深度精度的"
                              "主要瓶頸），代價是推論變慢；384或512值得一試",
            no_subpixel_help="關掉熱圖峰值的次像素精修，用來量化它的影響")

        if name == "preflight":
            p.add_argument("--frames", type=int, default=10,
                           help="試拍幾幀。受試者要坐在平常的位置")
            # preflight 不開視窗、不錄資料，下面那些選項對它沒有意義。
            continue

        # 視窗。
        _add_window_args(p)

        if name == "once":
            p.add_argument("--all-keypoints", action="store_true",
                           help="印出全部18點，不只角度用到的那幾個")
        if name in ("live", "baseline", "study", "monitor"):
            p.add_argument("--subject", default="受試者",
                           help="受試者代號，寫進基準檔與 CSV")
        if name == "run-plan":
            p.add_argument("plan", type=Path, nargs="?",
                           default=Path("plans/selftest.json"),
                           help="計畫檔（JSON）。不給就用 plans/selftest.json")
            p.add_argument("--subject", required=True,
                           help="受試者代號，例如 S02。一人一碼，不要重複用")
            p.add_argument("--out-dir", type=Path, default=Path("data/sessions"),
                           help="資料寫到 <out-dir>/<subject>/ 底下；作廢的段落搬到"
                                " <out-dir>-discarded/<subject>/")
            p.add_argument("--dry-run", action="store_true",
                           help="只檢查計畫檔並印出每一趟等同的 study 指令，不開相機")
            p.add_argument("--order-group", default=None,
                           help="這位受試者的順序組別（A、B）。平常不用給，程式會平衡分派並登記；"
                                "只有已經量過、還沒登記的人要補登記時才用")
            p.add_argument("--trips", default=None,
                           help="只跑這幾趟，用計畫檔裡的 id、逗號分隔，例如 --trips trip4,tiltA。"
                                "側傾只補一邊就在趟次後面加 :left 或 :right，例如 --trips tiltB:right。"
                                "同一個代號已經有資料時一定要給，程式會先列出每一趟的狀況")
        if name in ("live", "monitor"):
            p.add_argument("--baseline", type=Path, default=None,
                           help="個人基準檔，由 baseline 子指令產生。"
                                "指定之後印出的是相對這個人端正坐姿的偏移量")
            p.add_argument("--log", type=Path, default=None,
                           help="把每一幀寫成 CSV，含被略過的幀。"
                                "事後分析與 Kinovea 對標都需要這份原始資料")
            p.add_argument("--snapshots", type=Path, default=None,
                           help="每隔一段時間存一張左眼畫面到這個資料夾。"
                                "姿勢事後查證不了，沒有畫面的話量到的數字"
                                "既不能當誤報率、也不能當正確偵測的證據")
            p.add_argument("--condition", default="",
                           help="姿勢條件的名稱，例如 upright 或 forward。"
                                "寫進 CSV 標頭，彙整時靠它分組")
        if name == "live":
            p.add_argument("--seconds", type=float, default=None,
                           help="量測長度。不給就跑到 Ctrl-C 為止。"
                                "固定秒數的段落比較不會發生受試者忘記維持姿勢")
            p.add_argument("--trial", type=int, default=None,
                           help="同一個人同一種姿勢的第幾次，寫進 CSV 標頭")
        if name == "monitor":
            p.add_argument("--baseline-seconds", type=float, default=20.0,
                           help="按 c 之後取樣多久。一幀的零點沒有用，"
                                "單幀散佈與判定門檻是同一個量級")
            p.add_argument("--countdown", type=float, default=5.0,
                           help="按 c 之後先倒數幾秒讓受試者坐定。"
                                "這段時間的幀不進基準")
            p.add_argument("--baseline-dir", type=Path,
                           default=Path("data/baselines"),
                           help="當場取的基準存到這裡，檔名帶時間")
        if name in ("live", "study", "monitor"):
            p.add_argument("--margin", type=float, default=1.0,
                           help="遲滯寬度，單位是標準誤差的倍數。調高會減少誤報但"
                                "反應變慢、不動作的區間變寬")
            p.add_argument("--no-judge", action="store_true",
                           help="只印角度不做超標判定，用來收集原始資料")
            p.add_argument("--snapshot-every", type=float, default=10.0,
                           help="存畫面的間隔秒數。study 一定會存，live 要搭配 --snapshots")
            p.add_argument("--snapshot-raw", action="store_true", default=True,
                           help="快照另存一份不疊骨架與點名的原圖（快照資料夾的 raw/），"
                                "給 rating-pack 做外部評分者的盲評包。預設就會存")
            p.add_argument("--no-snapshot-raw", dest="snapshot_raw",
                           action="store_false",
                           help="只存疊加版快照，不另存原圖")
        if name in ("live", "baseline", "study", "monitor"):
            p.add_argument("--overwrite", action="store_true",
                           help="允許覆蓋既有的基準檔或記錄檔")
        if name == "baseline":
            p.add_argument("--out", type=Path, default=None,
                           help="預設是 data/baselines/<subject>.json")
            p.add_argument("--seconds", type=float, default=30.0,
                           help="取樣長度。實機約 5fps，30 秒約 150 幀。"
                                "不夠準的話程式會算出該取樣幾秒")
            p.add_argument("--countdown", type=int, default=3,
                           help="開始前的倒數秒數。剛坐下的十幾秒人還在調整，"
                                "那段的散佈明顯比後面大，會被平均進基準裡")
        if name == "study":
            p.add_argument("--conditions", default="upright,forward",
                           help="要量的姿勢，逗號分隔。名稱可以自己取，"
                                "程式不限定種類，只把它寫進 CSV 與檔名。"
                                "有給 --before-baseline 時可以是空字串，"
                                "那一趟就不取基準（表4 那一趟）")
            p.add_argument("--before-baseline", default=None,
                           help="取基準之前先量的姿勢，逗號分隔，例如 natural。"
                                "這些段落不扣基準、只記原始角度，分析時靠 "
                                "trip_id 與同一趟的 upright 配對。不給就與先前一樣")
            p.add_argument("--desk-level", default=None,
                           choices=["base", "desk-up", "seat-up"],
                           help="桌面相對手肘高度的做法：base 原桌椅、desk-up "
                                "桌腳墊高、seat-up 座面墊高加腳踏。寫進 CSV 標頭")
            p.add_argument("--lift-cm", type=float, default=None,
                           help="實際墊高幾公分。base 自動記 0")
            p.add_argument("--desk-offset-cm", type=float, default=None,
                           help="桌面高減手肘高（公分，保留正負號），操作者手量")
            p.add_argument("--task", default=None,
                           help="自然坐的任務名稱，只寫進 natural 段落。"
                                "不給時記 copy-text；要抄的文字由操作者準備")
            p.add_argument("--order-group", default=None,
                           help="順序效應的組別（A、B），寫進每一段的標頭。"
                                "run-plan 會自己帶，單獨跑 study 不用給")
            p.add_argument("--target-angle-deg", default=None,
                           help="側傾的目標角度，逗號分隔，依序對應這一趟的 "
                                "tilt-left、tilt-right 段落")
            p.add_argument("--measured-angle-deg", default=None,
                           help="側傾的量角器實測值，逗號分隔，依序對應側傾段落。"
                                "不給的話每段開始前會問")
            p.add_argument("--measured-end-angle-deg", default=None,
                           help="側傾量完那一段之後，量角器再讀一次的值，逗號分隔，"
                                "依序對應側傾段落。不給的話每段量完會問，"
                                "留空就只有開始值。看一段 60 秒內上身滑掉多少")
            p.add_argument("--azimuth-target-deg", default=None,
                           help="表4 那一趟的目標方位角，一個值套用到每段，"
                                "或逗號分隔依序每段一個。只是標記，"
                                "分析用實際算出的方位角")
            p.add_argument("--seconds", type=float, default=30.0,
                           help="取基準的取樣長度")
            p.add_argument("--seconds-each", type=float, default=60.0,
                           help="每一種姿勢量多久。固定秒數比 Ctrl-C 好，"
                                "段落短受試者才不會忘記維持姿勢")
            p.add_argument("--countdown", type=int, default=5,
                           help="每一段開始前的倒數秒數，讓受試者坐定。"
                                "實測 3 秒與 20 秒的基準誤差差了 3.5 倍")
            p.add_argument("--out-dir", type=Path, default=Path("data/sessions"),
                           help="資料寫到 <out-dir>/<subject>/ 底下，檔名自動產生")
            p.add_argument("--no-prompt", action="store_true",
                           help="不等按鍵，每一段印完指導語就直接開始。"
                                "自己一個人量、或在測試裡跑的時候用")

    return parser
