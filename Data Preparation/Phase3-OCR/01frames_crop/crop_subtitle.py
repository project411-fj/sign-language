"""把每一格畫面的「字幕」裁下來 (不含標題、人名)，給 02EasOCR/01EasOCR.py 逐格 OCR。
功能和 crop_text.py 相同，給字幕位置不固定的 part (13 之後) 用；裁好之後的流程和 part 1~12 完全一樣：
    crop_subtitle.py → 02EasOCR/01EasOCR.py → 02merge_frames.py → 03smooth_merged.py → 04pick_frames.py
    → 03Gemini_OCR/01gemini_ocr_batch.py → 02merge_frames.py → 03merge_frames.py → Phase5 OCR/

crop_text.py 用固定的位置 (畫面下方 80.5%~88%) 裁字幕；part 13 以後字幕的位置會變 (主播畫面一行字幕、
新聞畫面兩行字幕)，畫面下方還有標題和人名，所以先找出字幕在哪裡，再裁切。

分辨字幕的方法：看「更新頻率」
    1. 每 SAMPLE_SEC 秒 OCR 一格畫面下方的文字 (subtitle_ocr.py 的 read_band / lines_of)
    2. 依文字所在的高度分成幾「列」(整支影片所有片段一起分)；每一列的文字依時間接成一段一段 (一段 = 同一句文字)
    3. 「換一句」= 前一段一結束就接著另一段不同的文字 (中間沒有空白)
           字幕  幾秒就換一句，而且一句接一句                  → 換得最快
           標題  同一段文字停留十幾到幾十秒                    → 換得慢
           人名  出現幾秒就消失，不會接著換成另一段文字          → 幾乎不換
    4. 同一個高度在不同版面的角色不一樣 (主播畫面的字幕列，在新聞畫面可能是人名；主播畫面的標題列，
       在新聞畫面可能是第一行字幕)，所以每一段文字都和「同一段時間」的其他列比：
           這段文字前後 LOCAL_SEC 秒內，換句次數最多的那一列 = 字幕列，這段文字在字幕列裡 → 字幕
           不在字幕列裡，但出現和消失的時間都跟字幕列的某一句一樣 (前後差不到 SYNC_SEC 秒) → 兩行字幕的另一行
           (標題、人名會跨過好幾句字幕，不會剛好對齊同一句)
           附近都沒有換句 (< MIN_SWITCHES 次，例如很短的片段)：改看整支影片的統計，這一列每分鐘換 >= SUB_MIN_RATE 句、
           而且 >= 最快那一列的 SUB_REL_RATE 倍才算字幕
    5. 停留 >= STILL_SEC 秒的文字一定不是字幕
    判斷錯的影片可以在 SUBTITLE_ROWS 手動指定字幕的高度範圍 (指定之後只看高度)。
然後每句字幕的框 = 這句字幕在各格裡的文字框聯集，每個片段裁一個固定大小的區域 (所有字幕框的聯集，
01EasOCR 一次送一批，圖要一樣大)。裁切區域整個保留，只把取樣 OCR 判成標題、人名的框塗黑 (當時的字幕框
左右放寬到整個裁切區域，和標題框重疊的地方以字幕為準)：取樣 OCR 漏掉的字幕 (例如字認錯、信心值低) 也不會被塗黑，
01EasOCR 逐格 OCR 時還讀得到。

輸入：Data Preparation/videos/part_videos/<part>/<n>/<start>_<end>.mp4 (也讀 <n>/<範圍>/<start>_<end>.mp4)
輸出：01frames_crop/<part>/<n>/<start>_<end>_frames.mp4   裁好的每一格存成一支影片 (第 k 格 = crop_text.py 的 frame_00000k.jpg)
          02EasOCR/01EasOCR.py 和 04pick_frames.py 讀得懂 <start>_<end>_frames.mp4。
      01frames_crop/subtitle_boxes/<part>/<n>/<start>_<end>.json        找到的字幕框 (03Gemini_OCR/04filter_check.py 也會讀)
      01frames_crop/subtitle_boxes/<part>/<n>/<start>_<end>.lines.json  每格 OCR 到的文字行 (改了分辨字幕的參數重跑時不用再 OCR)
      01frames_crop/subtitle_boxes/<part>/<n>/_rows.json、_rows.png    每一列的高度、換句頻率、是不是字幕 (檢查用)
          _rows.png：橫軸是時間 (片段依序接起來)，縱軸是畫面高度；綠點 = 字幕、紅點 = 標題 / 人名 / 其他

執行後輸入 part：「13」、「13,14」或「all」。從 repo 根目錄執行 (和 crop_text.py 一樣)。
已經用目前的方法做完的片段會跳過；舊方法 (依字的大小分標題) 裁的片段會重做 (要重新 OCR 一次)。
"""
import json
import re
import subprocess
import sys
import threading
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "STT_check"))
import subtitle_ocr as so   # noqa: E402  讀字幕條、OCR、合併字幕的方法和參數 (TOP/LEFT、SAMPLE_SEC…) 沿用它的

OLD_MIN_CONF = so.MIN_CONF   # 沒記錄門檻的舊 .lines.json 是用這個值做的

# ========== 設定 ==========
INPUT_ROOT = Path("Data Preparation") / "videos" / "part_videos"
OUTPUT_ROOT = Path("Data Preparation") / "Phase3-OCR" / "01frames_crop"   # <part>/<n>/<start>_<end>_frames.mp4
BOX_ROOT = OUTPUT_ROOT / "subtitle_boxes"                                  # <part>/<n>/<start>_<end>.json

FFMPEG = "ffmpeg"
GPU = True           # True：解碼、裁切在 NVIDIA 顯卡上 (EasyOCR 是否用顯卡看 subtitle_ocr.py 的 GPU)
SCALE = 1            # 放大倍數；part 13 是 1080p，字幕字高約 50 像素，不用放大 (crop_text.py 是 2)
CRF = 18             # 影片品質 (x264 的 crf，越小越好；18 幾乎看不出差別)
NVENC = True         # True：用顯卡的 h264_nvenc 編碼 (省 CPU)；失敗時 (例如裁切區域太小) 自動改用 libx264
NVENC_ARGS = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "0",
              "-pix_fmt", "nv12"]   # cq 越小品質越好；NV12 直接送進 NVENC，不用轉格式
X264_ARGS = ["-c:v", "libx264", "-preset", "fast", "-crf", str(CRF), "-pix_fmt", "yuv420p"]
PAD_X = 6            # 字幕框左右多留幾個像素 (字幕條畫面的像素，畫面寬 1280 時)
PAD_Y = 2            # 上下多留幾個像素 (多留的邊不會超過相鄰的標題)
DROP_TEXT = re.compile(r"^\s*日期")   # 不是字幕的行 (例如每集開頭的「日期 115年 9 月30日」)
MARGIN = so.SAMPLE_SEC   # 字幕實際換句的時間在兩個取樣格之間：每句的框往前後多用這麼多秒，換句時兩句的框都留
OCR_MIN_CONF = 0.1   # 取樣 OCR 的信心值門檻 (subtitle_ocr.py 是 0.3)：這裡只要知道「哪裡有字」，字認錯沒關係；
                     # 0.3 會丟掉有認錯字的字幕 (例如「結合AI技術…」只有 0.15)，那段時間就整段塗黑。
                     # 改了這個值，.lines.json 會自動重新 OCR
HIDE_INSET_Y = 4     # 塗黑標題、人名的框上下各內縮幾個像素 (字幕條畫面的像素)：EasyOCR 的框比字大，
                     # 和上下相鄰的字幕框會重疊幾個像素，內縮才不會塗到沒偵測到的字幕

# ---- 分辨字幕 (更新頻率)
METHOD = "rate-v3"   # 改了分辨方法時換掉這個名字，已經裁好的片段就會重做 (改下面的參數也會自動重做)
                     # v3：保留字幕所在的整個裁切區域，只塗黑標題、人名 (v2 是只留偵測到的字幕框，其他塗黑)
ROW_BIN = 0.004      # 分列：文字行的中心高度 (佔畫面高度) 先依這個間隔統計
ROW_MIN_COUNT = 0.003   # 一個高度至少要有全部文字行的這個比例 (而且至少 3 行) 才算有一列 (零星的雜訊不算)
ROW_GAP = 0.02       # 相鄰的高度相差不到這麼多就算同一列 (同一列字幕的中心高度會差一點點)
MIN_ROW_SEC = 20     # 一列在整支影片累積出現不到這麼久 (秒) 就不當字幕 (偶爾出現的字)
MIN_ROW_FRAC = 0.05  # 影片很短時改用「影片長度的這個比例」
LOCAL_SEC = 10       # 每段文字和前後這麼多秒內的其他列比較換句次數
MIN_SWITCHES = 2     # 前後 LOCAL_SEC 秒內最快那一列至少要換這麼多次，才用「同一段時間比較」；不夠就看整支影片的統計
SYNC_SEC = 1.0       # 兩行字幕的另一行：出現、消失的時間和字幕列的同一句相差不到這麼多秒
SUB_MIN_RATE = 4.0   # (整支影片的統計) 字幕列每分鐘至少換幾句
SUB_REL_RATE = 0.4   # (整支影片的統計) 字幕列的換句頻率至少是最快那一列的這麼多倍
STILL_SEC = so.TITLE_MIN_SEC   # 字幕列裡同一段文字停留這麼久 (秒) 以上就不是字幕
SUBTITLE_ROWS = {}   # 自動判斷錯時手動指定：{"<part>/<n>": [(上, 下), ...]}，字幕的中心高度範圍 (佔畫面高度)，
                     # 例如 {"13/5": [(0.76, 0.84), (0.86, 0.90)]}；高度可以看 _rows.png 或 _rows.json
SAVE_PLOT = True     # 每支影片畫一張 _rows.png


# ---------------------------------------------------------------- 1. OCR 每一格畫面下方的文字
def band_geometry(w, h):
    """subtitle_ocr.read_band 讀的字幕條在原畫面的位置和縮放比例 (算法和 read_band 相同)。"""
    y1, y2 = int(h * so.TOP) // 2 * 2, min(h, (int(h * so.BOTTOM) + 1) // 2 * 2)
    x1, x2 = int(w * so.LEFT) // 2 * 2, min(w, (int(w * so.RIGHT) + 1) // 2 * 2)
    scale = so.FRAME_WIDTH / w
    ow, oh = max(2, round((x2 - x1) * scale / 2) * 2), max(2, round((y2 - y1) * scale / 2) * 2)
    return x1, y1, ow / (x2 - x1), oh / (y2 - y1)


def sample_lines(reader, video):
    """→ {"fps", "width", "height", "sample_sec", "times": [秒], "samples": [[文字行, ...], ...]}
    文字行 = {"y": 中心高度, "h": 字高 (都是佔畫面高度的比例), "text", "px": [x1, y1, x2, y2] (字幕條畫面的像素)}"""
    samples, times, frames, meta = [], [], [], None
    so.MIN_CONF = OCR_MIN_CONF                    # so.lines_of 用這個門檻丟掉低信心的字

    def flush():
        for (m, f), result in zip(frames, reader.readtext_batched([f for _, f in frames], batch_size=so.BATCH)):
            samples.append([{"y": round(l["y"], 4), "h": round(l["h"], 4), "text": l["text"],
                             "px": [round(float(v), 1) for v in l["px"]]} for l in so.lines_of(result, m)])
        frames.clear()

    for m, frame_no, band in so.read_band(video):
        meta = m
        times.append(round(frame_no / float(m["fps"]), 3))
        frames.append((m, band))
        if len(frames) == so.BATCH:
            flush()
    if frames:
        flush()
    if meta is None:
        raise RuntimeError("讀不到畫面")
    _, w, h, fps = so.video_info(video)
    return {"fps": str(fps), "width": w, "height": h, "sample_sec": meta["every"] / float(meta["fps"]),
            "min_conf": OCR_MIN_CONF, "times": times, "samples": samples}


# ---------------------------------------------------------------- 2. 依更新頻率找出字幕列
def find_rows(caches):
    """所有片段的文字行依中心高度分列 → [{"lo", "hi", "y"}, ...] (由上到下)"""
    ys = np.array([l["y"] for c in caches for ls in c["samples"] for l in ls])
    if not len(ys):
        return []
    edges = np.arange(0, 1 + ROW_BIN, ROW_BIN)
    count, _ = np.histogram(ys, edges)
    dense = np.flatnonzero(count >= max(3, ROW_MIN_COUNT * len(ys)))
    rows = []
    for i in dense:
        lo, hi = edges[i], edges[i + 1]
        if rows and lo - rows[-1]["hi"] < ROW_GAP:
            rows[-1]["hi"] = hi
        else:
            rows.append({"lo": lo, "hi": hi})
    for r in rows:
        inside = ys[(ys >= r["lo"]) & (ys <= r["hi"])]
        r["y"] = float(np.median(inside))
        r["lo"], r["hi"] = float(r["lo"] - ROW_BIN), float(r["hi"] + ROW_BIN)   # 邊緣的字也算進來
    return rows


def row_of(rows, y):
    for i, r in enumerate(rows):
        if r["lo"] <= y <= r["hi"]:
            return i
    return None


def track_rows(cache, rows):
    """一個片段裡每一列的文字依時間接成一段一段 (同一段 = 同一句文字)。
    每個文字行加上 "row" (第幾列，None = 不屬於任何列) 和 "seg" (屬於哪一段)。→ {列: [段, ...]}"""
    tracks = {}
    for k, lines in enumerate(cache["samples"]):
        for l in lines:
            r = l["row"] = row_of(rows, l["y"])
            if r is None:
                l["seg"] = None
                continue
            segs = tracks.setdefault(r, [])
            s = segs[-1] if segs else None
            if s and s["last"] < k and k - s["last"] <= 2 and \
                    max(so.similar(l["text"], s["prev"]), so.similar(l["text"], s["text"])) >= so.SAME_TEXT:
                s["last"], s["prev"] = k, l["text"]
            else:
                s = {"text": l["text"], "prev": l["text"], "first": k, "last": k}
                segs.append(s)
            l["seg"] = s
    for segs in tracks.values():
        for s in segs:
            s["sec"] = (s["last"] - s["first"] + 1) * cache["sample_sec"]
    return tracks


def is_switch(a, b):
    """前一段 a 一結束就接著另一段 b (中間最多空一格)，兩段都不是一閃而過的雜訊 → 換了一句"""
    return b["first"] - a["last"] <= 2 and min(a["sec"], b["sec"]) >= so.MIN_SEG_SEC


def classify_rows(key, caches):
    """一支影片的所有片段 → rows (每列加上整支影片的統計："sec" 出現秒數、"rate" 每分鐘換幾句、"sub" 整體看是不是字幕列、
    "sub_sec" 被判成字幕的秒數)。每段文字加上 "sub"，每個文字行加上 "title" (True = 不是字幕)。"""
    rows = find_rows(caches)
    for r in rows:
        r["sec"], r["switches"], r["texts"], r["sub_sec"] = 0.0, 0, 0, 0.0
    all_tracks = []
    for c in caches:
        tracks = track_rows(c, rows)
        all_tracks.append(tracks)
        for r, segs in tracks.items():
            rows[r]["sec"] += sum(s["sec"] for s in segs)
            rows[r]["texts"] += len(segs)
            rows[r]["switches"] += sum(is_switch(a, b) for a, b in zip(segs, segs[1:]))
    # 整支影片的統計 (附近沒有換句時用)
    total = sum(len(c["times"]) * c["sample_sec"] for c in caches)
    min_sec = min(MIN_ROW_SEC, MIN_ROW_FRAC * total)
    for r in rows:
        r["rate"] = r["switches"] / (r["sec"] / 60) if r["sec"] else 0.0
    best = max((r["rate"] for r in rows if r["sec"] >= min_sec), default=0.0)
    manual = SUBTITLE_ROWS.get(key)
    for r in rows:
        if manual is not None:
            r["sub"] = any(lo <= r["y"] <= hi for lo, hi in manual)
        else:
            r["sub"] = r["sec"] >= min_sec and r["rate"] >= SUB_MIN_RATE and r["rate"] >= SUB_REL_RATE * best

    # 每段文字和同一段時間的其他列比
    for c, tracks in zip(caches, all_tracks):
        local = max(1, round(LOCAL_SEC / c["sample_sec"]))
        sync = max(1, round(SYNC_SEC / c["sample_sec"]))
        switches = {r: [b["first"] for a, b in zip(segs, segs[1:]) if is_switch(a, b)] for r, segs in tracks.items()}
        for r, segs in tracks.items():
            for s in segs:
                if manual is not None:
                    sub = rows[r]["sub"]
                else:
                    lo, hi = s["first"] - local, s["last"] + local
                    count = {q: sum(lo <= k <= hi for k in ks) for q, ks in switches.items()}
                    top = max(count.values())
                    if top >= MIN_SWITCHES:
                        sub = count[r] == top                         # 這段時間換最快的列
                    else:
                        sub = rows[r]["sub"]                          # 附近沒有換句：看整支影片的統計
                s["sub"] = sub and s["sec"] < STILL_SEC
        # 兩行字幕的另一行：和別列被判成字幕的某一句同時出現、同時消失
        if manual is None:
            firsts = [(r, s) for r, segs in tracks.items() for s in segs if s["sub"]]
            for r, segs in tracks.items():
                for s in segs:
                    if not s["sub"] and s["sec"] < STILL_SEC:
                        s["sub"] = any(q != r and abs(t["first"] - s["first"]) <= sync and abs(t["last"] - s["last"]) <= sync
                                       for q, t in firsts)
        for r, segs in tracks.items():
            rows[r]["sub_sec"] += sum(s["sec"] for s in segs if s["sub"])
    for c in caches:
        for lines in c["samples"]:
            for l in lines:
                l["title"] = l["row"] is None or not l["seg"]["sub"]
    return rows


def signature(key, rows):
    """判斷結果有關的設定：和已經裁好的片段記錄的不一樣就重做。"""
    return {"rows": [round(r["y"], 3) for r in rows], "manual": [list(x) for x in SUBTITLE_ROWS.get(key, [])],
            "params": [LOCAL_SEC, MIN_SWITCHES, SYNC_SEC, SUB_MIN_RATE, SUB_REL_RATE, STILL_SEC, MIN_ROW_SEC, MIN_ROW_FRAC,
                       OCR_MIN_CONF, HIDE_INSET_Y]}


def save_rows(path, key, rows, caches):
    """_rows.json (每一列的統計) 和 _rows.png (檢查圖)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = ("y", "lo", "hi", "sec", "texts", "switches", "rate", "sub", "sub_sec")
    data = {"video": key, "method": METHOD, "manual": key in SUBTITLE_ROWS,
            "rows": [{k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keep} for r in rows]}
    path.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    if not SAVE_PLOT:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = {True: ([], []), False: ([], [])}
    offset = 0.0
    for c in caches:
        for t, lines in zip(c["times"], c["samples"]):
            for l in lines:
                pts[not l["title"]][0].append((offset + t) / 60)
                pts[not l["title"]][1].append(l["y"])
        offset += len(c["times"]) * c["sample_sec"]
    fig, ax = plt.subplots(figsize=(max(10, min(40, offset / 60 * 0.8)), 5))
    for sub, color in ((False, "#d62828"), (True, "#2a9d8f")):
        ax.scatter(*pts[sub], s=2, color=color, label="subtitle" if sub else "title / name / other")
    for r in rows:
        share = r["sub_sec"] / r["sec"] if r["sec"] else 0
        ax.axhspan(r["lo"], r["hi"], color="#999", alpha=0.08)
        ax.text(offset / 60, r["y"], f" y={r['y']:.3f}  {r['rate']:.1f}/min  {r['sec']:.0f}s  subtitle {share:.0%}",
                va="center", fontsize=8, color="#555")
    ax.set(xlim=(0, offset / 60 * 1.25), ylim=(1.0, so.TOP), xlabel="time (min, clips joined)",
           ylabel="text center (frame height)", title=f"{key}  subtitle (green) vs other (red) by update rate")
    ax.legend(loc="upper left", markerscale=4)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=100)
    plt.close(fig)


def describe(rows):
    parts = [f"y={r['y']:.3f} 每分鐘換 {r['rate']:.1f} 句、{r['sub_sec'] / r['sec']:.0%} 是字幕"
             for r in rows if r["sec"] >= 5]
    return "；".join(parts) or "沒有文字"


# ---------------------------------------------------------------- 3. 每句字幕的框
def build_info(cache):
    """(classify_rows 標好 title 的) cache → {"fps", "width", "height", "subs": [{"start", "end", "text", "box"}]}
    box 是原畫面像素。"""
    samples, times, sample_sec = cache["samples"], cache["times"], cache["sample_sec"]
    w, h = cache["width"], cache["height"]

    def joined(lines):
        picked = [l["text"] for l in sorted(lines, key=lambda l: l["y"]) if not l["title"]]
        return " ".join(picked) if picked else None

    texts = [joined(ls) for ls in samples]
    subs = so.segments(texts, times, times[-1] + sample_sec) if times else []

    bx, by, sx, sy = band_geometry(w, h)

    def to_frame(x1, y1, x2, y2):
        """字幕條畫面的像素框 → 原畫面的像素框"""
        return [max(0, int(bx + x1 / sx)), max(0, int(by + y1 / sy)),
                min(w, int(np.ceil(bx + x2 / sx))), min(h, int(np.ceil(by + y2 / sy)))]

    out = []
    for start, end, text, _ in subs:
        if DROP_TEXT.search(text):
            continue
        # 這句字幕的取樣格：時間在範圍內、文字和這句相似 (排除中間被丟掉的雜訊)
        ks = [k for k, t in enumerate(times)
              if start <= t < end and texts[k] is not None and so.similar(texts[k], text) >= so.SAME_TEXT]
        boxes = [l["px"] for k in ks for l in samples[k] if not l["title"]]
        titles = [l["px"] for k in ks for l in samples[k] if l["title"]]
        if not boxes:
            continue
        top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
        x1, y1 = min(b[0] for b in boxes) - PAD_X, top - PAD_Y
        x2, y2 = max(b[2] for b in boxes) + PAD_X, bottom + PAD_Y
        mid = (top + bottom) / 2
        for t in titles:                                  # 不要切到上下相鄰的標題、人名
            # EasyOCR 的框比字大，字幕框和標題框常常重疊 (例如字幕框下緣 82、標題框上緣 74)；
            # 重疊時在兩個框的邊中間切開 (實際量到的就是字幕條和標題條的分界)
            if t[0] > x2 or t[2] < x1:                    # 左右沒有重疊的字 (不會切到)
                continue
            if (t[1] + t[3]) / 2 > mid:                   # 在下面
                y2 = min(y2, (bottom + t[1]) / 2 if t[1] < bottom else t[1])
            else:                                         # 在上面
                y1 = max(y1, (top + t[3]) / 2 if t[3] > top else t[3] + 1)
        out.append({"start": round(start, 3), "end": round(end, 3), "text": text, "box": to_frame(x1, y1, x2, y2)})

    # 要塗黑的字：標題、人名 (和 DROP_TEXT 的行)，同一段文字的各格框取聯集，時間前後多 MARGIN 秒
    groups = {}
    for k, lines in enumerate(samples):
        for i, l in enumerate(lines):
            if not (l["title"] or DROP_TEXT.search(l["text"])):
                continue
            key = id(l["seg"]) if l.get("seg") is not None else (k, i)
            g = groups.setdefault(key, {"first": k, "text": l["text"], "px": list(l["px"])})
            g["last"] = k
            g["px"] = [min(g["px"][0], l["px"][0]), min(g["px"][1], l["px"][1]),
                       max(g["px"][2], l["px"][2]), max(g["px"][3], l["px"][3])]
    hides = []
    for g in groups.values():
        px = g["px"]
        if px[3] - px[1] <= 2 * HIDE_INSET_Y:
            continue
        hides.append({"start": round(times[g["first"]] - MARGIN, 3), "end": round(times[g["last"]] + MARGIN, 3),
                      "text": g["text"],
                      "box": to_frame(px[0] - PAD_X, px[1] + HIDE_INSET_Y, px[2] + PAD_X, px[3] - HIDE_INSET_Y)})
    return {"fps": cache["fps"], "width": w, "height": h, "subs": out, "hides": hides}


# ---------------------------------------------------------------- 2. 裁切每一格
def read_frames(video, codec, w, h, region):
    """依序產生裁切 (和放大) 後的每一格 NV12 畫面 (高 oh*3/2：前 oh 列是 Y，後 oh/2 列是交錯的 UV)。
    用 NV12 而不是 BGR：顯卡解出來就是 NV12，NVENC 也直接吃 NV12，省掉兩次在 CPU 上的色彩轉換。
    region = (x1, y1, x2, y2)，座標都是偶數。"""
    x1, y1, x2, y2 = region
    cw, ch = x2 - x1, y2 - y1
    ow, oh = cw * SCALE, ch * SCALE
    if GPU:
        decode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-c:v", f"{codec}_cuvid",
                  "-crop", f"{y1}x{h - y2}x{x1}x{w - x2}"]   # 上x下x左x右 要裁掉的像素
        vf = (f"scale_cuda=w={ow}:h={oh}:interp_algo=bicubic," if SCALE != 1 else "") + \
             "hwdownload,format=nv12,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    else:
        decode = []
        vf = f"crop={cw}:{ch}:{x1}:{y1}:exact=1" + (f",scale={ow}:{oh}:flags=bicubic" if SCALE != 1 else "")
    cmd = [FFMPEG, "-nostdin", "-loglevel", "error", *decode, "-i", str(video), "-an", "-vf", vf,
           "-fps_mode", "passthrough",                     # 每一格都輸出，不補格也不丟格
           "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"]
    size = ow * oh * 3 // 2
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=size * 4)
    errors = deque(maxlen=10)
    drain = threading.Thread(target=lambda: errors.extend(l.decode("utf-8", "replace").rstrip() for l in proc.stderr),
                             daemon=True)
    drain.start()
    finished = False
    try:
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                break
            yield np.frombuffer(data, np.uint8).reshape(oh * 3 // 2, ow)
        finished = True
    finally:
        if not finished:
            proc.kill()
        proc.stdout.close()
        code = proc.wait()
        drain.join(timeout=5)
        if finished and code != 0:
            raise RuntimeError(f"ffmpeg 讀取 {video} 失敗：\n" + "\n".join(errors))


def crop_frames(video, info, out_path):
    """裁切、塗黑後存成 out_path (mp4)。→ 寫了幾格。NVENC 失敗就改用 libx264 再做一次。"""
    if NVENC:
        try:
            return encode_frames(video, info, out_path, NVENC_ARGS)
        except (RuntimeError, OSError) as exc:   # ffmpeg 回傳錯誤 / 編碼器中途結束 (BrokenPipe)
            tqdm.write(f"  h264_nvenc 失敗，改用 libx264：{video.as_posix()} ({str(exc).splitlines()[-1]})")
    return encode_frames(video, info, out_path, X264_ARGS)


def encode_frames(video, info, out_path, codec_args):
    w, h = info["width"], info["height"]
    subs = info["subs"]
    # 裁切區域：所有字幕框的聯集，邊界往外擴到偶數 (GPU 的 NV12 格式和 yuv420p 影片都要求)
    x1 = min(s["box"][0] for s in subs) // 2 * 2
    y1 = min(s["box"][1] for s in subs) // 2 * 2
    x2 = min(w, (max(s["box"][2] for s in subs) + 1) // 2 * 2)
    y2 = min(h, (max(s["box"][3] for s in subs) + 1) // 2 * 2)
    fps = Fraction(info["fps"])
    codec = so.video_info(video)[0]
    ow, oh = (x2 - x1) * SCALE, (y2 - y1) * SCALE

    def local(box, full_width=False):
        """原畫面的框 → 裁切後畫面的框 (限制在畫面內)；full_width：左右用整個裁切區域"""
        bx1, by1, bx2, by2 = ((box[0] - x1) * SCALE, (box[1] - y1) * SCALE, (box[2] - x1) * SCALE, (box[3] - y1) * SCALE)
        if full_width:
            bx1, bx2 = 0, ow
        return max(0, bx1), max(0, by1), min(ow, bx2), min(oh, by2)

    # 字幕：左右用整個裁切區域的寬度 (換句時新的長字幕不會被前一句的短框切掉)
    spans = [(s["start"] - MARGIN, s["end"] + MARGIN, local(s["box"], True)) for s in subs]
    # 標題、人名：和裁切區域有重疊的才要塗
    hides = [(s["start"], s["end"], b) for s in info.get("hides", []) for b in [local(s["box"])]
             if b[2] > b[0] and b[3] > b[1]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp = out_path.with_name(out_path.stem + ".tmp.mp4")
    enc = subprocess.Popen(
        [FFMPEG, "-nostdin", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{ow}x{oh}", "-framerate", str(fps), "-i", "pipe:0",
         *codec_args,
         "-fps_mode", "passthrough", str(temp)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    errors = deque(maxlen=10)
    drain = threading.Thread(target=lambda: errors.extend(l.decode("utf-8", "replace").rstrip() for l in enc.stderr),
                             daemon=True)
    drain.start()

    def planes(box):
        """裁切後畫面的框 → NV12 裡 Y 和 UV (半高、U V 交錯) 的範圍"""
        bx1, by1, bx2, by2 = box
        return ((slice(by1, by2), slice(bx1, bx2)),
                (slice(oh + by1 // 2, oh + (by2 + 1) // 2), slice(bx1 // 2 * 2, (bx2 + 1) // 2 * 2)))

    n = 0
    try:
        for n, frame in enumerate(read_frames(video, codec, w, h, (x1, y1, x2, y2)), 1):
            t = (n - 1) / float(fps)
            covered = [b for s, e, b in hides if s <= t < e]
            if not covered:                              # 沒有標題、人名：整個裁切區域原樣保留
                enc.stdin.write(frame.tobytes())
                continue
            masked = frame.copy()
            for b in covered:                            # 塗黑標題、人名 (NV12 的黑色：Y = 16、U = V = 128)
                (ys, xs), (us, uxs) = planes(b)
                masked[ys, xs], masked[us, uxs] = 16, 128
            for s, e, b in spans:                        # 當時的字幕框放回原畫面 (標題框和字幕框重疊的地方以字幕為準)
                if s <= t < e:
                    (ys, xs), (us, uxs) = planes(b)
                    masked[ys, xs], masked[us, uxs] = frame[ys, xs], frame[us, uxs]
            enc.stdin.write(masked.tobytes())
        enc.stdin.close()
    except Exception:
        enc.kill()
        raise
    finally:
        code = enc.wait()
        drain.join(timeout=5)
    if code != 0:
        raise RuntimeError(f"ffmpeg 寫入 {out_path} 失敗：\n" + "\n".join(errors))
    temp.replace(out_path)                               # 寫完才改名：有 mp4 就表示這個片段做完了
    return n


# ---------------------------------------------------------------- 主程式
def load_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path, data, indent=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")
    temp.replace(path)


def ocr_clip(part, video, state):
    """一個片段的 OCR 結果：做過就讀檔，沒做過就 OCR 再存檔；失敗 → None"""
    path = BOX_ROOT / part / so.clip_number(video) / f"{video.stem}.lines.json"
    cache = load_json(path)
    if cache is not None and cache.get("min_conf", OLD_MIN_CONF) <= OCR_MIN_CONF:   # 門檻較高時做的要重新 OCR
        state["ocr_skipped"] += 1
        return cache
    if state["reader"] is None:
        import easyocr
        state["reader"] = easyocr.Reader(["ch_tra"], gpu=so.GPU, verbose=False)
    try:
        cache = sample_lines(state["reader"], video)
    except Exception as exc:
        state["failed"].append((video, exc))
        return None
    write_json(path, cache, indent=None)
    state["ocr_done"] += 1
    return cache


def crop_video(part, n, caches, state):
    """一支影片 <n> 的所有片段 (caches = {片段: OCR 結果})：分辨字幕 → 裁切 (沒用目前的設定裁過的)。"""
    key = f"{part}/{n}"
    rows = classify_rows(key, list(caches.values()))
    save_rows(BOX_ROOT / part / n / "_rows", key, rows, list(caches.values()))
    sig = signature(key, rows)
    state["rows"].append(f"  {key}：{describe(rows)}" + ("  (手動指定)" if key in SUBTITLE_ROWS else ""))
    if not any(r["sub_sec"] for r in rows):
        state["no_rows"].append(key)

    for video, cache in caches.items():
        box_path = BOX_ROOT / part / n / f"{video.stem}.json"
        out_path = OUTPUT_ROOT / part / n / f"{video.stem}_frames.mp4"
        old = load_json(box_path)
        if old and old.get("method") == METHOD and old.get("rows") == sig and "frames" in old and out_path.exists():
            state["skipped"] += 1                     # 已經用目前的設定裁好了
            continue
        try:
            info = build_info(cache)
            info.update(method=METHOD, rows=sig)
            write_json(box_path, info)
            if not info["subs"]:
                out_path.unlink(missing_ok=True)      # 舊方法裁的影片不要留著 (01EasOCR 會讀到)
                state["no_sub"].append(video)
                continue
            info["frames"] = crop_frames(video, info, out_path)
            write_json(box_path, info)
            state["frames"] += info["frames"]
            state["cropped"] += 1
        except Exception as exc:
            state["failed"].append((video, exc))


def main():
    parts = so.parse_parts(input("part (例如 13、13,14 或 all): "), INPUT_ROOT)
    if not parts:
        print("沒有輸入 part")
        return
    reader = None
    for part in parts:
        clips = so.list_clips(INPUT_ROOT / part) if (INPUT_ROOT / part).is_dir() else []
        print(f"\npart {part}：共 {len(set(map(so.clip_number, clips)))} 支影片、{len(clips)} 個片段")
        state = {"reader": reader, "failed": [], "no_sub": [], "no_rows": [], "rows": [],
                 "ocr_done": 0, "ocr_skipped": 0, "cropped": 0, "skipped": 0, "frames": 0}

        # 1. OCR 每個片段 (做過的直接讀檔)
        groups = {}
        bar = tqdm(clips, desc=f"OCR part {part}")
        for video in bar:
            cache = ocr_clip(part, video, state)
            if cache is not None:
                groups.setdefault(so.clip_number(video), {})[video] = cache
            bar.set_postfix(clip=f"{so.clip_number(video)}/{video.stem}", new=state["ocr_done"],
                            done_before=state["ocr_skipped"], failed=len(state["failed"]))
        reader = state["reader"]

        # 2、3. 每支影片分辨字幕、裁切
        bar = tqdm(sorted(groups, key=int), desc=f"crop part {part}")
        for n in bar:
            crop_video(part, n, groups[n], state)
            bar.set_postfix(video=f"{part}/{n}", cropped=state["cropped"], skipped=state["skipped"],
                            frames=state["frames"], failed=len(state["failed"]))

        print("\n".join(state["rows"]))
        print(f"part {part} 完成：OCR 新做 {state['ocr_done']} 個片段；裁切 {state['cropped']} 個片段 ({state['frames']} 格)，"
              f"{state['skipped']} 個已經做過 (跳過) → {OUTPUT_ROOT / part}")
        for key in state["no_rows"]:
            print(f"  {key} 找不到字幕列：看 {BOX_ROOT / key / '_rows.png'}，需要的話在 SUBTITLE_ROWS 手動指定")
        for video in state["no_sub"]:
            print(f"  沒找到字幕 (沒有輸出) {video.as_posix()}")
        for video, exc in state["failed"]:
            print(f"  失敗 {video.as_posix()}：{exc}")


if __name__ == "__main__":
    main()
