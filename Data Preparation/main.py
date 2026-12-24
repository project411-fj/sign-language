import base64
import codecs
import importlib.util
import os
import queue
import re
import subprocess
import sys
import threading
from collections import namedtuple
import time
import tkinter as tk
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

DP = Path(__file__).resolve().parent                     # Data Preparation/
REPO = DP.parent                                         # 各支程式的路徑都是從 repo 根目錄算的
BASE = DP / "Phase1-filter"                              # 02signer_track.py、03clipV3.py 所在的資料夾


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, BASE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = load_module("signer_track", "02signer_track.py")   # 找位置、逐格判斷
clip = load_module("clip_v3", "03clipV3.py")            # 剪輯
api_keys = load_module("api_keys", REPO / "GUI" / "Backend" / "api_keys.py")   # 讀 Data/API_KEY.txt，跟 GUI 共用

# ---------- Phase3～5 OCR 路徑 ----------
P3, P4, P5 = DP / "Phase3-OCR", DP / "Phase4-Keypoint", DP / "Phase5-Pause"
OCR_OUT = P3 / "OCR_output"
TRAIN_DATA = REPO / "Data"                               # 訓練資料 (03segments、03labels)，Data Training/ 從這裡讀
PART_VIDEOS = DP / "videos" / "part_videos"
cropper = load_module("crop_manual", P3 / "01frames_crop" / "crop_manual.py")   # 字幕區間的讀寫、哪些片段要裁
# mode：multi = 一次輸入所有 part (例如「13,14」)；single = 一次一個 part；notebook = 執行 notebook 的程式格
# out / suffix：用來算每個 part 已經有幾個片段的輸出 (fps 那一步是一個 fps_<part>.csv)
Step = namedtuple("Step", "key phase label script mode out suffix")
STEPS = [
    Step("crop", "Phase3", "裁出字幕 (用手動框選的區間)", P3 / "01frames_crop/crop_manual.py", "multi",
         P3 / "01frames_crop", ".mp4"),
    Step("easyocr", "Phase3", "EasyOCR 逐格辨識", P3 / "02EasOCR/01EasOCR.py", "multi", OCR_OUT / "01EasOCR_text", ".txt"),
    Step("merge1", "Phase3", "相似的連續格合併成一句", P3 / "02EasOCR/02merge_frames.py", "multi",
         OCR_OUT / "02EasOCR_merged", ".txt"),
    Step("smooth", "Phase3", "去掉太短的雜訊區間", P3 / "02EasOCR/03smooth_merged.py", "multi",
         OCR_OUT / "02EasOCR_merged", ".txt"),
    Step("pick", "Phase3", "每句挑代表畫面", P3 / "02EasOCR/04pick_frames.py", "multi", OCR_OUT / "03EasOCR_frame", ".jpg"),
    Step("gemini", "Phase3", "Gemini 重新辨識 (要 GEMINI_API_KEY)", P3 / "03Gemini_OCR/01gemini_ocr_batch.py", "multi",
         OCR_OUT / "04GeminiOCR_context", ".txt"),
    Step("merge2", "Phase3", "合併", P3 / "03Gemini_OCR/02merge_frames.py", "multi", OCR_OUT / "05GeminiOCR_merged", ".txt"),
    Step("merge3", "Phase3", "再合併相似的句子", P3 / "03Gemini_OCR/03merge_frames.py", "multi",
         OCR_OUT / "06GeminiOCR_merged", ".txt"),
    Step("clean", "Phase3", "清掉名牌、標題、署名", P3 / "03Gemini_OCR/04clean_labels.py", "multi",
         OCR_OUT / "07GeminiOCR_clean", ".txt"),
    Step("keypoint", "Phase4", "手 + 身體關鍵點，合併成 156 維", P4 / "02keypoint.ipynb", "notebook",
         P4 / "Keypoint_output" / "02combined", ".npy"),
    Step("fps", "Phase5", "讀每個片段的 fps", P5 / "OCR/01get_fps.py", "single", P5 / "output" / "01fps", None),
    Step("pause", "Phase5", "依動作能量找停頓、調整起訖格", P5 / "OCR/02find_sign_pauses.py", "single",
         P5 / "output" / "02pause", ".txt"),
    Step("trim", "Phase5", "裁掉句子頭尾沒有人的部分", P5 / "OCR/02-1find_sign_pauses.py", "multi",
         P5 / "output" / "02pause", ".txt"),
    Step("split", "Phase5", "切成一句一個 .npy + 標籤", P5 / "OCR/03split_npy.py", "multi",
         TRAIN_DATA / "03labels", ".txt"),
]

# 在子程序裡執行 02keypoint.ipynb：設定格 (改掉 PARTS) → 共用函式 → run_all() → 合併。
# 依內容找程式格 (不靠格的順序)，%%writefile 那格不執行 (keypoint_workers.py 已經在資料夾裡)
NB_RUNNER = r"""
import json, sys
cells = ["".join(c["source"]) for c in json.load(open(sys.argv[1], encoding="utf-8"))["cells"]
         if c["cell_type"] == "code"]
def cell(key):
    found = [c for c in cells if key in c and not c.lstrip().startswith("%%")]
    if not found:
        raise SystemExit(f"02keypoint.ipynb 裡找不到含有 {key!r} 的程式格")
    return found[0]
g = {"__name__": "__nb__"}
exec(cell("PARTS ="), g)
g["PARTS"] = sys.argv[2]
exec(cell("import keypoint_workers as kw"), g)
g["run_all"]()
exec(cell("def combine_part"), g)
"""

# 一支影片 <n> 在各階段的輸出資料夾 (底下都是 <part>/<n>/<start>_<end>*)。區間改過重剪時，舊片段的輸出要移走
OLD_CLIPS = DP / "videos" / "_old_clips"
CROP_STAGES = [clip.KEYPOINT_OUTPUT, *(P4 / "Keypoint_output" / d for d in ("01hand", "01pose", "01face", "02combined")),
               *(P5 / "output" / d for d in ("02pause", "02check_plots")), *(TRAIN_DATA / d for d in ("03labels", "03segments"))]   # 跟裁切範圍有關的
ALL_STAGES = [PART_VIDEOS, P3 / "01frames_crop", P3 / "01frames_crop" / "subtitle_boxes",
              *(OCR_OUT / d for d in ("01EasOCR_text", "02EasOCR_merged", "03EasOCR_frame", "04GeminiOCR_context",
                                      "05GeminiOCR_merged", "06GeminiOCR_merged", "07GeminiOCR_clean")), *CROP_STAGES]
CLIP_RE = re.compile(r"(\d{6}_\d{6})[_.]")


def stale_files(num, n, items):
    """這次要剪的區間 items = [(起, 迄, 範圍)] 以外的舊片段，和裁切範圍改過的片段，在各階段的檔案 → [路徑]"""
    logged = clip.logged_boxes(num, n)
    boxes = {f"{s:06d}_{e:06d}": box for s, e, box in items}
    changed = {c for c, box in boxes.items() if logged.get(c, box) != box}
    out = []
    for root in ALL_STAGES:
        folder = root / num / n
        for path in folder.rglob("*") if folder.is_dir() else []:
            m = CLIP_RE.match(path.name)
            if m and path.is_file() and (m[1] not in boxes or (m[1] in changed and root in CROP_STAGES)):
                out.append(path)
    return out


def archive(files):
    """移到 videos/_old_clips/<時間>/ (保留在 Data Preparation 底下的相對路徑；Data/ 裡的檔案放在 _Data/ 底下)。"""
    root = OLD_CLIPS / time.strftime("%Y%m%d_%H%M%S")
    for path in files:
        target = root / (path.relative_to(DP) if path.is_relative_to(DP) else Path("_Data") / path.relative_to(TRAIN_DATA))
        target.parent.mkdir(parents=True, exist_ok=True)
        path.replace(target)
    return root


def step_outputs(step, part):
    """重跑 step 之前要移走的舊輸出 (這個 part 的資料夾 / 檔案，只列存在的)。
    smooth、trim 是直接改前一步的輸出，移走就沒有輸入了，所以不列。失敗紀錄檔也要移走：留著的話，程式只會重跑紀錄裡的檔案。"""
    kp, p5 = P4 / "Keypoint_output", P5 / "output"
    paths = {
        "keypoint": [kp / "01hand" / part, kp / "01pose" / part, kp / "02combined" / part,
                     P4 / f"failed_combine_part_{part}.txt"],
        "fps": [p5 / "01fps" / f"fps_{part}.csv"],
        "pause": [p5 / "02pause" / part, p5 / "02check_plots" / part, P5 / "OCR" / f"failed_pause_part_{part}.txt"],
        "split": [TRAIN_DATA / "03labels" / part, TRAIN_DATA / "03segments" / part, P5 / "OCR" / f"failed_segments_part_{part}.txt"],
        "smooth": [], "trim": [],
    }.get(step.key, [step.out / part])
    # 只剩空資料夾的不算
    return [path for path in paths if path.is_file() or any(f.is_file() for f in path.rglob("*"))]


TQDM_RE = re.compile(r"^(.*?):?\s*(\d{1,3})%\|.*?\|\s*(\d+)/(\d+)")
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def clip_keys(root, suffix):
    """root (= 某一步的 <part> 資料夾) 底下有輸出的片段：{(n, "start_end")}。"""
    if not root.is_dir():
        return set()
    keys = set()
    for path in root.rglob(f"*{suffix}"):
        rel = path.relative_to(root).parts
        if len(rel) >= 2:   # part 資料夾本身的檔案 (例如 clean_log.txt) 不算
            keys.add((rel[0], "_".join(path.stem.split("_")[:2])))
    return keys


def kill_tree(proc):
    """連同子程序 (ffmpeg、Process pool) 一起結束。"""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()

CAND_MIN_SEC = 5        # 候選位置累積至少出現幾秒才列出來 (比 02signer_track 寬鬆，讓你自己挑)
MAX_CANDIDATES = 15     # 最多列幾個候選
THUMB_H = 160           # 縮圖高度
GRID_COLS = 3           # 縮圖一列幾個
PREVIEW_W = 360         # 確認區間時，起 / 中 / 迄畫面的寬度


class Cancelled(Exception):
    pass


def hex_color(k):
    b, g, r = st.COLORS[k % len(st.COLORS)]
    return f"#{r:02x}{g:02x}{b:02x}"


def fmt_time(sec):
    sec = int(round(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def png_b64(img):
    ok, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode() if ok else None


def resize_h(img, h):
    return cv2.resize(img, (max(1, round(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA)


def resize_w(img, w):
    return cv2.resize(img, (w, max(1, round(img.shape[0] * w / img.shape[1]))), interpolation=cv2.INTER_AREA)


def grab(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok else None


def longest_run(seen):
    """(最長連續出現的取樣格數, 起, 迄)；中間漏掉 1~2 格也算連續 (跟 02signer_track 相同)。"""
    seen = sorted(seen)
    best, best_s, best_e = 1, seen[0], seen[0]
    run, run_s = 1, seen[0]
    for a, b in zip(seen, seen[1:]):
        if b - a <= 3:
            run += b - a
        else:
            run, run_s = 1, b
        if run > best:
            best, best_s, best_e = run, run_s, b
    return best, best_s, best_e


def region(boxes):
    """這群大部分時候的框 (去掉最極端的 5%) 再往外留 MARGIN → (x1, y1, x2, y2) (跟 02signer_track 相同)。"""
    b = np.array(boxes)
    x1, y1 = np.percentile(b[:, 0], 5), np.percentile(b[:, 1], 5)
    x2, y2 = np.percentile(b[:, 2], 95), np.percentile(b[:, 3], 95)
    mw, mh = st.MARGIN * (x2 - x1), st.MARGIN * (y2 - y1)
    return max(0.0, x1 - mw), max(0.0, y1 - mh), min(1.0, x2 + mw), min(1.0, y2 + mh)


def find_candidates(model, video, progress, stop):
    """每 DETECT_SEC 秒取一格找人，依位置分群 → 候選位置 (含縮圖)。"""
    _, _, _, fps, total = st.video_info(video)
    every = max(1, round(fps * st.DETECT_SEC))
    n_samples = total // every + 1
    people, frames = [], []
    gen = st.read_frames(video, every)
    try:
        for frame in gen:
            if stop.is_set():
                raise Cancelled
            frames.append(frame)
            if len(frames) == st.BATCH:
                people += st.people_in(model, frames)
                frames = []
                progress(len(people), n_samples)
        if frames:
            people += st.people_in(model, frames)
            progress(len(people), len(people))
    finally:
        gen.close()          # 中途停止時把 ffmpeg 關掉
    if not people:
        raise RuntimeError(f"{video} 讀不到畫面")
    n_samples = len(people)

    # 依位置分群 (跟 02signer_track.find_positions 相同)
    groups = []
    for i, boxes in enumerate(people):
        for b in boxes:
            if b[3] - b[1] < st.MIN_PERSON:
                continue
            scores = [st.iou(b, g["center"]) for g in groups]
            k = int(np.argmax(scores)) if scores else -1
            if k >= 0 and scores[k] >= st.SAME_PLACE_IOU:
                g = groups[k]
                g["boxes"].append(b)
                g["seen"].add(i)
                if len(g["boxes"]) % 20 == 0:
                    g["center"] = tuple(np.median(g["boxes"], 0))
            else:
                groups.append({"boxes": [b], "seen": {i}, "center": b})

    found = [{"boxes": list(g["boxes"]), "seen": set(g["seen"]), "region": region(g["boxes"]),
              "center": tuple(np.median(g["boxes"], 0))}
             for g in groups if len(g["seen"]) * st.DETECT_SEC >= CAND_MIN_SEC]
    found.sort(key=lambda f: -len(f["seen"]))
    # 合併「幾乎同一個位置」的群：比較的是各群的中位數框，而且合併後不更新 (固定用出現最多那群的)；
    # 如果用合併後重算的範圍來比，範圍會越併越大，最後把手語員跟新聞畫面裡的人串成一個大框
    merged = []
    for f in found:
        k = next((k for k, m in enumerate(merged) if st.iou(f["center"], m["center"]) >= st.MERGE_IOU), -1)
        if k >= 0:
            merged[k]["boxes"] += f["boxes"]
            merged[k]["seen"] |= f["seen"]
            merged[k]["region"] = region(merged[k]["boxes"])
        else:
            merged.append(f)
    merged = sorted(merged, key=lambda f: -len(f["seen"]))[:MAX_CANDIDATES]

    # 所有位置群 (手動點人時，用點到的人的框找它屬於哪一群，取那群的範圍與出現時間)
    meta = {"every": every, "fps": fps, "n_samples": n_samples,
            "groups": [{"center": g["center"], "seen": set(g["seen"]),
                        "region": region(g["boxes"]) if len(g["boxes"]) >= 3 else None} for g in groups]}

    # 每個候選：取最長連續出現那段的中間一格當縮圖
    cap = cv2.VideoCapture(str(video))
    out = []
    try:
        for idx, f in enumerate(merged):
            _, run_s, run_e = longest_run(f["seen"])
            frame_idx = (run_s + run_e) // 2 * every
            out.append(make_candidate(grab(cap, frame_idx), frame_idx, to_position(f["region"]), f["seen"], meta))
            progress(idx + 1, len(merged))
    finally:
        cap.release()
    return out, meta


def to_position(r):
    """(x1, y1, x2, y2) → (TOP, BOTTOM, LEFT, RIGHT)，往外取到 0.01 (跟 02signer_track 相同)。"""
    x1, y1, x2, y2 = r
    return (float(np.floor(y1 * 100) / 100), float(np.ceil(y2 * 100) / 100),
            float(np.floor(x1 * 100) / 100), float(np.ceil(x2 * 100) / 100))


def make_candidate(frame, frame_idx, position, seen, meta, manual=False):
    """候選位置的資料與縮圖 (左：整個畫面畫上範圍，右：範圍內放大，下方時間軸：綠色 = 出現的時間)。"""
    every, fps, n_samples = meta["every"], meta["fps"], meta["n_samples"]
    if frame is None:
        frame = np.zeros((360, 640, 3), np.uint8)
    h, w = frame.shape[:2]
    top, bottom, left, right = position
    full = frame.copy()
    cv2.rectangle(full, (round(left * w), round(top * h)), (round(right * w), round(bottom * h)),
                  (0, 0, 255), max(2, w // 200))
    crop = frame[round(top * h):round(bottom * h), round(left * w):round(right * w)]
    parts = [resize_h(full, THUMB_H), np.full((THUMB_H, 6, 3), 255, np.uint8)]
    if crop.size:
        parts.append(resize_h(crop, THUMB_H))
    img = np.hstack(parts)
    strip = np.full((14, img.shape[1], 3), 70, np.uint8)
    W = img.shape[1]
    for i in seen:
        a = int(i * W / n_samples)
        strip[:, a:max(a + 1, int((i + 1) * W / n_samples))] = (80, 200, 80)
    img = np.vstack([img, strip])
    seen = sorted(seen)
    run = longest_run(seen)[0] * st.DETECT_SEC if seen else 0
    presence = len(seen) * st.DETECT_SEC
    return {
        "position": position,
        "frame_idx": frame_idx,
        "seen": seen,
        "presence": presence,
        "run": run,
        "first": seen[0] * every / fps if seen else frame_idx / fps,
        "last": seen[-1] * every / fps if seen else frame_idx / fps,
        "share": len(seen) / n_samples,
        "recommended": manual or (presence >= st.MIN_PRESENCE_SEC and run >= st.MIN_RUN_SEC),
        "manual": manual,
        "png": png_b64(img),
    }


PERSON_COLORS = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0),
                 (0, 128, 255), (128, 0, 255), (0, 255, 128), (255, 128, 0)]


def detect_people(model, frame):
    """這一格裡所有的人 (不限制大小、手臂) → [((x1, y1, x2, y2) 佔畫面比例, 信心值), ...]，由左到右。"""
    r = model.predict([frame], imgsz=640, conf=0.3, device=st.DEVICE, verbose=False)[0]
    if r.boxes is None or not len(r.boxes):
        return []
    boxes = r.boxes.xyxyn.cpu().numpy()
    conf = r.boxes.conf.cpu().numpy()
    return sorted(((tuple(map(float, b)), float(c)) for b, c in zip(boxes, conf)), key=lambda p: p[0][0])


class PersonPicker(tk.Toplevel):
    """列出某個候選縮圖畫面裡的所有人，點選正確的手語員。"""

    DISPLAY_W, DISPLAY_H, CROP_H = 960, 540, 150

    def __init__(self, app, ci):
        super().__init__(app)
        self.app, self.ci = app, ci
        cand = app.candidates[ci]
        self.title(f"候選 {ci + 1}：點選正確的手語員")
        every = app.cand_meta["every"]
        # 可以切換的畫面：這個候選出現過的取樣格 (沒有的話就只有縮圖那一格)
        self.frames = sorted({i * every for i in cand["seen"]} | {cand["frame_idx"]})
        self.pos = self.frames.index(cand["frame_idx"])
        self.step = max(1, len(self.frames) // 20)

        nav = ttk.Frame(self, padding=6)
        nav.pack(fill="x")
        ttk.Button(nav, text="◀ 換一張", command=lambda: self.move(-self.step)).pack(side="left")
        ttk.Button(nav, text="換一張 ▶", command=lambda: self.move(self.step)).pack(side="left", padx=6)
        self.info = tk.StringVar()
        ttk.Label(nav, textvariable=self.info).pack(side="left", padx=10)
        ttk.Label(self, text="直接點畫面上的人，或點下方的人像 (灰色虛線 = 原本候選的範圍)",
                  padding=(6, 0)).pack(anchor="w")
        self.canvas = tk.Canvas(self, width=self.DISPLAY_W, height=self.DISPLAY_H, highlightthickness=0, cursor="hand2")
        self.canvas.pack(padx=6, pady=6)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Motion>", self.on_motion)
        self.people_row = ttk.Frame(self, padding=6)
        self.people_row.pack(fill="x")
        self.images = []
        self.hover = None
        self.transient(app)
        self.grab_set()
        self.show()

    def move(self, d):
        self.pos = min(max(0, self.pos + d), len(self.frames) - 1)
        self.show()

    def show(self):
        idx = self.frames[self.pos]
        self.frame_idx = idx
        self.frame = grab(self.app.cap, idx)
        if self.frame is None:
            self.info.set("讀不到這一格")
            return
        self.people = detect_people(self.app.get_model(), self.frame)
        fps = self.app.cand_meta["fps"]
        self.info.set(f"{fmt_time(idx / fps)}   ({self.pos + 1}/{len(self.frames)})   找到 {len(self.people)} 個人")

        h, w = self.frame.shape[:2]
        s = min(self.DISPLAY_W / w, self.DISPLAY_H / h)
        self.dw, self.dh = round(w * s), round(h * s)
        self.canvas.configure(width=self.dw, height=self.dh)
        self.images = [tk.PhotoImage(data=png_b64(cv2.resize(self.frame, (self.dw, self.dh), interpolation=cv2.INTER_AREA)))]
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.images[0])
        top, bottom, left, right = self.app.candidates[self.ci]["position"]
        self.canvas.create_rectangle(left * self.dw, top * self.dh, right * self.dw, bottom * self.dh,
                                     outline="#888", width=2, dash=(6, 4))
        self.rects = []
        for i, (b, conf) in enumerate(self.people):
            color = self.color(i)
            r = self.canvas.create_rectangle(b[0] * self.dw, b[1] * self.dh, b[2] * self.dw, b[3] * self.dh,
                                             outline=color, width=2)
            self.canvas.create_text(b[0] * self.dw + 4, b[1] * self.dh + 2, anchor="nw", text=f"{i + 1}",
                                    fill=color, font=("", 14, "bold"))
            self.rects.append(r)
        self.hover = None

        for wdg in self.people_row.winfo_children():
            wdg.destroy()
        if not self.people:
            ttk.Label(self.people_row, text="這一格沒有偵測到人，請換一張").pack(anchor="w")
        for i, (b, conf) in enumerate(self.people):
            x1, y1, x2, y2 = round(b[0] * w), round(b[1] * h), round(b[2] * w), round(b[3] * h)
            crop = self.frame[y1:y2, x1:x2]
            if not crop.size:
                continue
            img = tk.PhotoImage(data=png_b64(resize_h(crop, self.CROP_H)))
            self.images.append(img)
            tk.Button(self.people_row, image=img, compound="top", cursor="hand2",
                      text=f"人 {i + 1}  高 {b[3] - b[1]:.0%}  信心 {conf:.2f}", fg=self.color(i),
                      command=lambda b=b: self.choose(b)).pack(side="left", padx=3)

    def color(self, i):
        bb, g, r = PERSON_COLORS[i % len(PERSON_COLORS)]
        return f"#{r:02x}{g:02x}{bb:02x}"

    def person_at(self, x, y):
        """滑鼠位置上的人 (重疊時取最小的框)。"""
        x, y = x / self.dw, y / self.dh
        hits = [(i, (b[2] - b[0]) * (b[3] - b[1])) for i, (b, _) in enumerate(self.people)
                if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(hits, key=lambda t: t[1])[0] if hits else None

    def on_motion(self, event):
        i = self.person_at(event.x, event.y)
        if i == self.hover:
            return
        if self.hover is not None:
            self.canvas.itemconfigure(self.rects[self.hover], width=2)
        if i is not None:
            self.canvas.itemconfigure(self.rects[i], width=5)
        self.hover = i

    def on_click(self, event):
        i = self.person_at(event.x, event.y)
        if i is not None:
            self.choose(self.people[i][0])

    def choose(self, box):
        frame, idx = self.frame, self.frame_idx
        self.destroy()
        self.app.apply_person(self.ci, box, frame, idx)


class RegionPicker(tk.Toplevel):
    """每支影片取一格畫面，用滑鼠拖曳框出字幕的區間；這支影片的所有片段都用這個區間裁。"""

    DISPLAY_W, DISPLAY_H, MIN_DRAG = 960, 540, 8

    def __init__(self, app, videos):
        super().__init__(app)
        self.title("設定字幕區間")
        self.videos = videos                       # [(part, n, [片段, ...])]
        self.regions = {p: cropper.load_regions(p) for p in {v[0] for v in videos}}
        self.region = None                         # 目前框的 [上, 下, 左, 右] (比例)
        self.last = None                           # 上一次儲存的區間
        self.frame = None
        self.start = None

        side = ttk.Frame(self, padding=6)
        side.pack(side="left", fill="y")
        self.count_var = tk.StringVar()
        ttk.Label(side, textvariable=self.count_var).pack(anchor="w")
        holder = ttk.Frame(side)
        holder.pack(fill="both", expand=True)
        self.listbox = tk.Listbox(holder, exportselection=False, width=20)
        sb = ttk.Scrollbar(holder, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self.on_list)
        for _ in videos:
            self.listbox.insert("end", "")

        body = ttk.Frame(self, padding=6)
        body.pack(side="left", fill="both", expand=True)
        nav = ttk.Frame(body)
        nav.pack(fill="x")
        ttk.Button(nav, text="◀ 換一張", command=lambda: self.move(-1)).pack(side="left")
        ttk.Button(nav, text="換一張 ▶", command=lambda: self.move(1)).pack(side="left", padx=6)
        self.info = tk.StringVar()
        ttk.Label(nav, textvariable=self.info).pack(side="left", padx=6)
        ttk.Label(body, text="在畫面上拖曳框出字幕 (重新拖曳就重框)。框好後可以換幾張畫面，確認長字幕、兩行字幕也在框裡").pack(
            anchor="w", pady=(4, 0))
        self.canvas = tk.Canvas(body, width=self.DISPLAY_W, height=self.DISPLAY_H, highlightthickness=0,
                                cursor="crosshair", bg="black")
        self.canvas.pack(pady=6)
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        ttk.Label(body, text="裁出來的畫面：").pack(anchor="w")
        self.preview = tk.Canvas(body, width=self.DISPLAY_W, height=130, highlightthickness=0, bg="#ddd")
        self.preview.pack()
        row = ttk.Frame(body)
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="儲存，下一支 (Enter)", command=self.save_next).pack(side="right")
        ttk.Button(row, text="其餘未設定的都用這個區間", command=self.save_rest).pack(side="right", padx=6)
        ttk.Button(row, text="套用上一次儲存的區間", command=self.use_last).pack(side="left")
        self.bind("<Return>", lambda e: self.save_next())

        self.transient(app)
        self.grab_set()
        for i in range(len(videos)):
            self.mark(i)
        self.open(next((i for i in range(len(videos)) if not self.saved(i)), 0))

    def saved(self, i):
        part, n, _ = self.videos[i]
        return self.regions[part].get(n)

    def mark(self, i):
        part, n, clips = self.videos[i]
        self.listbox.delete(i)
        self.listbox.insert(i, f"{'✓' if self.saved(i) else '   '} {part}/{n}  ({len(clips)} 段)")
        if self.saved(i):
            self.listbox.itemconfigure(i, foreground="#2a7")
        self.count_var.set(f"已設定 {sum(bool(self.saved(k)) for k in range(len(self.videos)))}/{len(self.videos)} 支")

    def on_list(self, _):
        picked = self.listbox.curselection()
        if picked and picked[0] != self.i:
            self.open(picked[0])

    def open(self, i):
        self.i = i
        self.listbox.selection_clear(0, "end")
        self.listbox.selection_set(i)
        self.listbox.see(i)
        clips = self.videos[i][2]
        # 可以切換的畫面：每個片段的 1/4、1/2、3/4 處；先看最長的片段 (檔案最大) 的中間
        self.shots = [(c, f) for c in clips for f in (0.25, 0.5, 0.75)]
        self.pos = self.shots.index((max(clips, key=lambda c: c.stat().st_size), 0.5))
        self.region = self.saved(i)
        self.show()

    def move(self, d):
        self.pos = (self.pos + d) % len(self.shots)
        self.show()

    def show(self):
        part, n, _ = self.videos[self.i]
        path, frac = self.shots[self.pos]
        cap = cv2.VideoCapture(str(path))
        self.frame = grab(cap, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * frac))
        cap.release()
        self.canvas.delete("all")
        self.info.set(f"part {part} 影片 {n}：片段 {path.stem}   ({self.pos + 1}/{len(self.shots)})"
                      + ("" if self.frame is not None else "   讀不到這一格，請換一張"))
        if self.frame is not None:
            h, w = self.frame.shape[:2]
            s = min(self.DISPLAY_W / w, self.DISPLAY_H / h)
            self.dw, self.dh = round(w * s), round(h * s)
            self.canvas.configure(width=self.dw, height=self.dh)
            self.image = tk.PhotoImage(data=png_b64(cv2.resize(self.frame, (self.dw, self.dh),
                                                               interpolation=cv2.INTER_AREA)))
            self.canvas.create_image(0, 0, anchor="nw", image=self.image)
        self.draw()

    def draw(self):
        """畫出目前的框，並顯示裁出來的樣子。"""
        self.canvas.delete("region")
        self.preview.delete("all")
        if self.region is None or self.frame is None:
            return
        top, bottom, left, right = self.region
        self.canvas.create_rectangle(left * self.dw, top * self.dh, right * self.dw, bottom * self.dh,
                                     outline="#f33", width=2, tags="region")
        h, w = self.frame.shape[:2]
        x1, y1, x2, y2 = cropper.pixels(self.region, w, h)
        s = min(self.DISPLAY_W / (x2 - x1), 130 / (y2 - y1), 1)
        size = max(1, round((x2 - x1) * s)), max(1, round((y2 - y1) * s))
        self.crop_image = tk.PhotoImage(data=png_b64(cv2.resize(self.frame[y1:y2, x1:x2], size,
                                                                interpolation=cv2.INTER_AREA)))
        self.preview.create_image(0, 0, anchor="nw", image=self.crop_image)

    def on_press(self, event):
        if self.frame is not None:
            self.start = (event.x, event.y)

    def drag_box(self, event):
        x, y = min(max(0, event.x), self.dw), min(max(0, event.y), self.dh)
        sx, sy = self.start
        return min(sx, x), min(sy, y), max(sx, x), max(sy, y)

    def on_drag(self, event):
        if self.start:
            self.canvas.delete("region")
            self.canvas.create_rectangle(*self.drag_box(event), outline="#f33", width=2, tags="region")

    def on_release(self, event):
        if not self.start:
            return
        x1, y1, x2, y2 = self.drag_box(event)
        self.start = None
        if x2 - x1 >= self.MIN_DRAG and y2 - y1 >= self.MIN_DRAG:   # 太小 = 不小心點到，保留原本的框
            self.region = [round(y1 / self.dh, 4), round(y2 / self.dh, 4),
                           round(x1 / self.dw, 4), round(x2 / self.dw, 4)]
        self.draw()

    def use_last(self):
        if self.last is None:
            return messagebox.showinfo("字幕區間", "這次還沒有儲存過區間", parent=self)
        self.region = list(self.last)
        self.draw()

    def store(self, indices):
        for i in indices:
            part, n, _ = self.videos[i]
            self.regions[part][n] = list(self.region)
            self.mark(i)
        for part in {self.videos[i][0] for i in indices}:
            cropper.save_regions(part, self.regions[part])
        self.last = list(self.region)

    def save_next(self):
        if self.region is None:
            return messagebox.showinfo("字幕區間", "請先在畫面上拖曳框出字幕", parent=self)
        self.store([self.i])
        order = [*range(self.i + 1, len(self.videos)), *range(self.i)]
        nxt = next((i for i in order if not self.saved(i)), None)
        if nxt is not None:
            return self.open(nxt)
        self.listbox.selection_set(self.i)
        if messagebox.askyesno("字幕區間", "所有影片都設定好了，要關閉這個視窗嗎？", parent=self):
            self.destroy()

    def save_rest(self):
        if self.region is None:
            return messagebox.showinfo("字幕區間", "請先在畫面上拖曳框出字幕", parent=self)
        rest = [i for i in range(len(self.videos)) if i != self.i and not self.saved(i)]
        if messagebox.askyesno("字幕區間", f"這支和其餘 {len(rest)} 支未設定的影片都用這個區間？", parent=self):
            self.store([self.i, *rest])
            self.listbox.selection_set(self.i)


class Bar:
    """給 02signer_track.scan 用的進度條 (取代 tqdm)；按「停止」時丟出 Cancelled 讓 ffmpeg 結束。"""

    def __init__(self, app, stage, total):
        self.app, self.stage, self.total, self.done = app, stage, total, 0

    def update(self, n=1):
        if self.app.stop.is_set():
            raise Cancelled
        self.done += n
        self.app.progress(self.stage, self.done, self.total)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("手語員片段擷取")
        self.geometry("1400x900")
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.busy = False
        self.model = None
        self.video = None
        self.cap = None              # 預覽用
        self.candidates = []
        self.cand_vars = []
        self.cand_meta = None
        self.positions = []
        self.intervals = []          # [(起, 迄, 位置編號)]，格號從 0 開始
        self.refined = []            # 每個區間頭尾縮了幾格、裁切範圍、提醒 (st.refine 的結果)
        self.keep = []
        self.fps = 30.0
        self.total = 0
        self.images = []             # PhotoImage 要留著參考，不然會被回收
        self.preview_img = None
        self._last_progress = 0.0
        self.proc = None             # 分頁 3 正在跑的子程序
        self._status_gen = 0
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(50, self._poll)

    def on_close(self):
        if self.proc is not None:
            if not messagebox.askyesno("關閉", "還有程式在執行，要停止並關閉嗎？"):
                return
            self.stop.set()
            kill_tree(self.proc)
        self.destroy()

    # ---------- 版面 ----------
    def _build(self):
        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        self.video_var = tk.StringVar(value="尚未載入影片")
        ttk.Label(top, textvariable=self.video_var).pack(side="left")
        self.btn_stop = ttk.Button(top, text="停止", command=self.stop.set, state="disabled")
        self.btn_stop.pack(side="right")

        main = ttk.PanedWindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=6)

        # 左側：選 part、選影片
        side = ttk.Frame(main, padding=(0, 0, 6, 0))
        ttk.Label(side, text=f"Part (點選可多選)").pack(anchor="w")
        self.part_list = tk.Listbox(side, selectmode="multiple", exportselection=False, height=8, width=28)
        self.part_list.pack(fill="x")
        self.part_list.bind("<<ListboxSelect>>", lambda e: self.refresh_videos())
        ttk.Label(side, text="影片 (Ctrl / Shift 多選，雙擊直接處理)").pack(anchor="w", pady=(8, 0))
        vf = ttk.Frame(side)
        vf.pack(fill="both", expand=True)
        self.video_list = tk.Listbox(vf, selectmode="extended", exportselection=False, width=28)
        vsb = ttk.Scrollbar(vf, orient="vertical", command=self.video_list.yview)
        self.video_list.configure(yscrollcommand=vsb.set)
        self.video_list.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.video_list.bind("<Double-1>", lambda e: self.start_queue())
        row = ttk.Frame(side)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="全選", command=lambda: self.video_list.selection_set(0, "end")).pack(side="left")
        ttk.Button(row, text="只選未處理", command=self.select_unprocessed).pack(side="left", padx=4)
        self.btn_queue = ttk.Button(side, text="開始處理選取的影片", command=self.start_queue)
        self.btn_queue.pack(fill="x")
        self.btn_next = ttk.Button(side, text="跳過這支，換下一支", command=self.next_video)
        self.btn_next.pack(fill="x", pady=4)
        self.btn_load = ttk.Button(side, text="從其他位置載入影片…", command=self.load_video)
        self.btn_load.pack(fill="x")
        self.queue_var = tk.StringVar(value="")
        ttk.Label(side, textvariable=self.queue_var, wraplength=220).pack(anchor="w", pady=4)
        ttk.Label(side, text="✓ = 02intervals 已經有區間檔", foreground="#666").pack(anchor="w")
        main.add(side, weight=0)

        self.nb = ttk.Notebook(main)
        main.add(self.nb, weight=1)

        # 分頁 1：選手語員
        tab1 = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab1, text="1. 選擇手語員")
        bar1 = ttk.Frame(tab1)
        bar1.pack(fill="x")
        ttk.Label(bar1, text="勾選是手語員的縮圖 (左：整個畫面與範圍，右：範圍內的放大，下方綠色 = 出現的時間)").pack(side="left")
        self.btn_track = ttk.Button(bar1, text="用勾選的手語員找出現時間 →", command=self.start_track)
        self.btn_track.pack(side="right")
        self.btn_refind = ttk.Button(bar1, text="重新找位置", command=self.start_find)
        self.btn_refind.pack(side="right", padx=6)
        self.cand_frame = self._scrollable(tab1)

        # 分頁 2：確認時間
        tab2 = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab2, text="2. 確認出現時間")
        bar2 = ttk.Frame(tab2)
        bar2.pack(fill="x")
        self.summary_var = tk.StringVar()
        ttk.Label(bar2, textvariable=self.summary_var).pack(side="left")
        self.btn_clip = ttk.Button(bar2, text="確認，儲存區間並剪輯", command=lambda: self.save_intervals(True))
        self.btn_clip.pack(side="right")
        self.btn_save = ttk.Button(bar2, text="只儲存區間", command=lambda: self.save_intervals(False))
        self.btn_save.pack(side="right", padx=6)
        ttk.Button(bar2, text="全不選", command=lambda: self.set_all(False)).pack(side="right")
        ttk.Button(bar2, text="全選", command=lambda: self.set_all(True)).pack(side="right", padx=6)

        self.timeline = tk.Canvas(tab2, height=60, bg="white", highlightthickness=1, highlightbackground="#ccc")
        self.timeline.pack(fill="x", pady=6)
        self.timeline.bind("<Configure>", lambda e: self.draw_timeline())
        self.timeline.bind("<Button-1>", self.on_timeline_click)

        body = ttk.PanedWindow(tab2, orient="horizontal")
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        cols = ("use", "start", "end", "dur", "trim", "pos", "warn")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse")
        for c, text, w in zip(cols, ("剪", "開始", "結束", "長度", "頭 / 尾縮", "位置", "提醒"),
                              (40, 90, 90, 70, 100, 60, 300)):
            self.tree.heading(c, text=text)
            self.tree.column(c, width=w, anchor="center")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        self.tree.bind("<Double-1>", lambda e: self.toggle_selected())
        self.tree.bind("<space>", lambda e: self.toggle_selected())
        body.add(left, weight=1)
        right = ttk.Frame(body)
        ttk.Label(right, text="雙擊或按空白鍵：切換要不要剪這個區間").pack(anchor="w")
        self.preview = ttk.Label(right)
        self.preview.pack(anchor="n")
        body.add(right, weight=0)

        # 分頁 3：Phase3～5 OCR 路徑
        tab3 = ttk.Frame(self.nb, padding=6)
        self.nb.add(tab3, text="3. 字幕 OCR → 關鍵點 → 切句")
        ttk.Label(tab3, text="選 part (part_videos 底下) 和要跑的步驟，依序執行；裁字幕前先按「設定字幕區間…」，"
                             "每支影片框一個區間。參數在各支程式開頭改。").pack(anchor="w")
        body3 = ttk.Frame(tab3)
        body3.pack(fill="both", expand=True, pady=6)
        pf = ttk.Frame(body3)
        pf.pack(side="left", fill="y")
        ttk.Label(pf, text="Part (點選可多選)").pack(anchor="w")
        self.step_part_list = tk.Listbox(pf, selectmode="multiple", exportselection=False, width=16)
        self.step_part_list.pack(fill="y", expand=True)
        self.step_part_list.bind("<<ListboxSelect>>", lambda e: self.refresh_steps())
        ttk.Button(pf, text="重新整理", command=self.load_step_parts).pack(fill="x", pady=(4, 0))

        sf = ttk.Frame(body3)
        sf.pack(side="left", fill="both", expand=True, padx=(8, 0))
        cols = ("use", "phase", "step", "script", "status")
        self.step_tree = ttk.Treeview(sf, columns=cols, show="headings", selectmode="browse", height=len(STEPS))
        for c, text, w, anchor in zip(cols, ("跑", "階段", "步驟", "程式", "已有輸出的片段 (選取的 part)"),
                                      (40, 70, 260, 300, 420), ("center", "center", "w", "w", "w")):
            self.step_tree.heading(c, text=text)
            self.step_tree.column(c, width=w, anchor=anchor, stretch=c == "status")
        self.step_tree.pack(fill="both", expand=True)
        self.step_tree.bind("<Double-1>", lambda e: self.toggle_step())
        self.step_tree.bind("<space>", lambda e: self.toggle_step())
        self.step_use = {s.key: True for s in STEPS}
        for s in STEPS:
            self.step_tree.insert("", "end", iid=s.key,
                                  values=("✓", s.phase, s.label, s.script.relative_to(DP).as_posix(), ""))
        row3 = ttk.Frame(sf)
        row3.pack(fill="x", pady=(6, 0))
        ttk.Label(row3, text="雙擊或按空白鍵：切換要不要跑這一步").pack(side="left")
        self.btn_steps = ttk.Button(row3, text="執行勾選的步驟", command=self.start_steps)
        self.btn_steps.pack(side="right")
        ttk.Button(row3, text="設定字幕區間…", command=self.open_regions).pack(side="right", padx=6)
        ttk.Button(row3, text="全不選", command=lambda: self.set_steps(False)).pack(side="right", padx=6)
        ttk.Button(row3, text="全選", command=lambda: self.set_steps(True)).pack(side="right")

        # 下方：進度與訊息
        bottom = ttk.Frame(self, padding=6)
        bottom.pack(fill="x")
        row = ttk.Frame(bottom)
        row.pack(fill="x")
        self.stage_var = tk.StringVar(value="待命")
        ttk.Label(row, textvariable=self.stage_var, width=70).pack(side="left")
        self.pbar = ttk.Progressbar(row, mode="determinate", maximum=1)
        self.pbar.pack(side="left", fill="x", expand=True, padx=6)
        self.pct_var = tk.StringVar()
        ttk.Label(row, textvariable=self.pct_var, width=22).pack(side="left")
        self.logbox = tk.Text(bottom, height=8, state="disabled", wrap="word")
        self.logbox.pack(fill="x", pady=(6, 0))

        self.action_buttons = [self.btn_load, self.btn_queue, self.btn_next, self.btn_track, self.btn_refind,
                               self.btn_clip, self.btn_save, self.btn_steps]
        self.load_parts()
        self.load_step_parts()

    def _scrollable(self, parent):
        holder = ttk.Frame(parent)
        holder.pack(fill="both", expand=True, pady=6)
        canvas = tk.Canvas(holder, highlightthickness=0)
        sb = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        wheel = lambda e: canvas.yview_scroll(int(-e.delta / 120), "units")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))
        return inner

    # ---------- 執行緒 / 進度 ----------
    def post(self, fn, *args):
        self.q.put((fn, args))

    def _poll(self):
        try:
            while True:
                fn, args = self.q.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        self.after(50, self._poll)

    def log(self, text):
        self.logbox.configure(state="normal")
        self.logbox.insert("end", text + "\n")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")

    def progress(self, stage, done, total):
        """背景執行緒呼叫；每 0.1 秒最多更新一次畫面。"""
        now = time.monotonic()
        if done < total and now - self._last_progress < 0.1:
            return
        self._last_progress = now
        self.post(self._show_progress, stage, done, total)

    def _show_progress(self, stage, done, total):
        self.stage_var.set(stage)
        self.pbar.configure(maximum=max(total, 1), value=min(done, total))
        self.pct_var.set(f"{done}/{total} ({done / max(total, 1):.0%})")

    def run_task(self, name, fn, *args, then=None):
        """在背景執行 fn；成功的話，按鈕恢復後再執行 then (在主執行緒)。"""
        if self.busy:
            return
        self.busy = True
        self.stop.clear()
        for b in self.action_buttons:
            b.configure(state="disabled")
        self.btn_stop.configure(state="normal")

        def target():
            ok = False
            try:
                fn(*args)
                ok = True
            except Cancelled:
                self.post(self.log, f"{name}：已停止")
                self.post(self.stage_var.set, f"{name}：已停止")
            except Exception as exc:
                self.post(self.log, f"{name} 失敗：\n{traceback.format_exc()}")
                self.post(messagebox.showerror, name, str(exc))
                self.post(self.stage_var.set, f"{name}：失敗")
            finally:
                self.post(self._task_done, then if ok else None)
        threading.Thread(target=target, daemon=True).start()

    def _task_done(self, then=None):
        self.busy = False
        for b in self.action_buttons:
            b.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        if then:
            then()

    def get_model(self):
        if self.model is None:
            self.post(self.stage_var.set, f"載入模型 {st.WEIGHTS}…")
            self.model = st.YOLO(st.WEIGHTS)
        return self.model

    # ---------- 選影片 ----------
    def load_parts(self):
        """source_videos/ 底下有 .mp4 的資料夾 = part。"""
        root = st.SOURCE_ROOT
        parts = [d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*.mp4"))] if root.is_dir() else []
        self.parts = sorted(parts, key=lambda p: (0, int(p)) if p.isdigit() else (1, p))
        self.part_list.delete(0, "end")
        for p in self.parts:
            self.part_list.insert("end", f"{p}  ({sum(1 for _ in (root / p).glob('*.mp4'))} 支)")
        self.video_paths = []
        self.pending = []
        if not self.parts:
            self.log(f"{root} 裡沒有 part 資料夾，請用「從其他位置載入影片」")

    def refresh_videos(self):
        """列出選取的 part 的影片 (保留原本的選取)。"""
        chosen = {self.video_paths[i] for i in self.video_list.curselection()}
        self.video_paths = []
        for i in self.part_list.curselection():
            folder = st.SOURCE_ROOT / self.parts[i]
            self.video_paths += sorted(folder.glob("*.mp4"), key=lambda p: (len(p.stem), p.stem))
        self.video_list.delete(0, "end")
        for idx, v in enumerate(self.video_paths):
            done = (st.OUTPUT / v.parent.name / f"{v.stem}_frames.txt").exists()
            mark = "▶ " if v == self.video else ("✓ " if done else "   ")
            self.video_list.insert("end", f"{mark}{v.parent.name}/{v.name}")
            if done:
                self.video_list.itemconfigure(idx, foreground="#2a7")
            if v in chosen:
                self.video_list.selection_set(idx)

    def select_unprocessed(self):
        self.video_list.selection_clear(0, "end")
        for i, v in enumerate(self.video_paths):
            if not (st.OUTPUT / v.parent.name / f"{v.stem}_frames.txt").exists():
                self.video_list.selection_set(i)

    def start_queue(self):
        if self.busy:
            return
        picked = [self.video_paths[i] for i in self.video_list.curselection()]
        if not picked:
            return messagebox.showinfo("處理影片", "請先在左邊選 part 和影片")
        self.pending = picked
        self.log(f"要依序處理 {len(picked)} 支影片：" + "、".join(f"{v.parent.name}/{v.name}" for v in picked))
        self.next_video()

    def next_video(self):
        if self.busy:
            return
        if not self.pending:
            self.queue_var.set("佇列裡沒有影片了")
            return
        video = self.pending.pop(0)
        self.queue_var.set(f"處理中：{video.parent.name}/{video.name}\n之後還有 {len(self.pending)} 支")
        self.open_video(video)

    def after_video_done(self):
        """一支影片儲存 / 剪完：更新清單，換下一支。"""
        self.refresh_videos()
        if self.pending:
            self.next_video()
        else:
            self.queue_var.set("佇列裡的影片都處理完了")
            messagebox.showinfo("完成", "選取的影片都處理完了")

    # ---------- 1. 找位置 ----------
    def load_video(self):
        path = filedialog.askopenfilename(
            title="選擇影片", initialdir=str(st.SOURCE_ROOT) if st.SOURCE_ROOT.is_dir() else None,
            filetypes=[("影片", "*.mp4 *.mkv *.webm *.mov *.avi"), ("全部", "*.*")])
        if path:
            self.pending = []
            self.queue_var.set(f"處理中：{Path(path).name}")
            self.open_video(Path(path))

    def open_video(self, path):
        self.video = Path(path)
        self.refresh_videos()
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(self.video))
        _, w, h, self.fps, self.total = st.video_info(self.video)
        self.video_var.set(f"{self.video}   ({w}×{h}, {self.fps:.2f} fps, {fmt_time(self.total / self.fps)})"
                           f"   → part {self.video.parent.name}，編號 {self.video.stem}")
        self.positions, self.intervals, self.keep = [], [], []
        self.fill_tree()
        out = self.interval_file()
        if out.exists():
            self.log(f"注意：{out} 已經存在，儲存時會詢問是否覆蓋")
        self.start_find()

    def interval_file(self):
        return st.OUTPUT / self.video.parent.name / f"{self.video.stem}_frames.txt"

    def start_find(self):
        if self.video is None:
            return messagebox.showinfo("找位置", "請先載入影片")
        self.nb.select(0)
        video = self.video
        self.log(f"開始找 {video.name} 裡的手語員位置…")

        def task():
            model = self.get_model()
            cands, meta = find_candidates(model, video, lambda d, t: self.progress("1/3 找手語員位置", d, t), self.stop)
            self.post(self.show_candidates, cands, meta)
        self.run_task("找位置", task)

    def show_candidates(self, cands, meta=None, checked=None):
        for w in self.cand_frame.winfo_children():
            w.destroy()
        self.images.clear()
        if meta is not None:
            self.cand_meta = meta
        self.candidates, self.cand_vars = cands, []
        if not cands:
            self.log(f"找不到累積出現 {CAND_MIN_SEC} 秒以上的人，請確認影片或調整 CAND_MIN_SEC")
            return
        for i, c in enumerate(cands):
            img = tk.PhotoImage(data=c["png"]) if c["png"] else None
            self.images.append(img)
            var = tk.BooleanVar(value=c["recommended"] if checked is None else checked[i])
            self.cand_vars.append(var)
            tag = "  (手動選)" if c.get("manual") else ("  (建議)" if c["recommended"] else "")
            text = (f"候選 {i + 1}{tag}   {st.box_name(c['position'])}\n"
                    f"出現 {c['presence'] / 60:.1f} 分鐘 ({c['share']:.0%})，最長連續 {c['run'] / 60:.1f} 分鐘\n"
                    f"{fmt_time(c['first'])} ~ {fmt_time(c['last'])}")
            cell = tk.Frame(self.cand_frame, relief="groove", bd=1)
            cell.grid(row=i // GRID_COLS, column=i % GRID_COLS, padx=4, pady=4, sticky="nw")
            tk.Checkbutton(cell, image=img, text=text, compound="top", variable=var,
                           justify="left", anchor="w", padx=4, pady=4).pack(anchor="w")
            ttk.Button(cell, text="框錯了？從畫面裡點選手語員…",
                       command=lambda i=i: self.open_picker(i)).pack(anchor="e", padx=4, pady=(0, 4))
        if meta is not None:
            n_rec = sum(c["recommended"] for c in cands)
            self.stage_var.set("1/3 找手語員位置：完成")
            self.log(f"找到 {len(cands)} 個候選位置，其中 {n_rec} 個符合 02signer_track 的條件 (已預先勾選)，"
                     "框錯的可以按「框錯了？」點選正確的人，確認後按「用勾選的手語員找出現時間」")

    def open_picker(self, ci):
        if self.busy:
            return messagebox.showinfo("點選手語員", "請等目前的工作完成")
        PersonPicker(self, ci)

    def apply_person(self, ci, box, frame, frame_idx):
        """點選的人 → 找它所屬的位置群 (取那群的範圍與出現時間)，加成新的候選 (勾選)，原本的候選取消勾選。"""
        meta = self.cand_meta
        scores = [(st.iou(box, g["center"]), len(g["seen"]), g) for g in meta["groups"] if g["region"] is not None]
        scores = [s for s in scores if s[0] >= st.SAME_PLACE_IOU]
        if scores:
            g = max(scores, key=lambda s: (s[1], s[0]))[2]       # 符合的群裡出現最多次的
            reg, seen = g["region"], g["seen"]
        else:                                                       # 很少出現的位置：直接用點的框往外留 MARGIN
            x1, y1, x2, y2 = box
            mw, mh = st.MARGIN * (x2 - x1), st.MARGIN * (y2 - y1)
            reg, seen = (max(0.0, x1 - mw), max(0.0, y1 - mh), min(1.0, x2 + mw), min(1.0, y2 + mh)), set()
        position = to_position(reg)
        checked = [v.get() for v in self.cand_vars]
        checked[ci] = False
        same = next((j for j, c in enumerate(self.candidates)
                     if j != ci and st.iou(st.as_xyxy(c["position"]), st.as_xyxy(position)) >= st.MERGE_IOU), None)
        if same is not None:            # 已經有這個位置的候選：直接勾它
            checked[same] = True
            self.show_candidates(self.candidates, checked=checked)
            self.log(f"點選的人就是候選 {same + 1} 的位置 ({st.box_name(self.candidates[same]['position'])})，"
                     f"已勾選候選 {same + 1}、取消候選 {ci + 1}")
            return
        new = make_candidate(frame, frame_idx, position, seen, meta, manual=True)
        self.candidates.insert(ci + 1, new)
        checked.insert(ci + 1, True)
        self.show_candidates(self.candidates, checked=checked)
        self.log(f"已加入候選 {ci + 2} {st.box_name(position)} (出現 {new['presence'] / 60:.1f} 分鐘)，"
                 f"並取消勾選候選 {ci + 1}" + ("" if seen else "；這個位置很少被偵測到，範圍直接用點選的框"))

    # ---------- 2. 逐格判斷 ----------
    def start_track(self):
        chosen = [c for c, v in zip(self.candidates, self.cand_vars) if v.get()]
        if not chosen:
            return messagebox.showinfo("找出現時間", "請至少勾選一個手語員")
        positions = [c["position"] for c in chosen]
        video = self.video
        self.log("用這些位置逐格判斷：" + "、".join(st.box_name(p) for p in positions))

        def task():
            model = self.get_model()
            total = st.video_info(video)[4]
            scores, fps, tested = st.scan(model, video, positions, Bar(self, "2/3 逐格判斷手語員出現時間", total))
            labels = st.decide(scores, fps)
            intervals = st.to_intervals(labels, fps)
            self.post(self.log, f"判斷了 {tested} 格 (共 {len(labels)} 格)，找到 {len(intervals)} 個區間")
            refined = st.refine(model, video, positions, intervals,
                                Bar(self, "2/3 修正區間頭尾、計算裁切範圍", sum(e - s + 1 for s, e, _ in intervals)))
            intervals = [(r["start"], r["end"], k) for r, (_, _, k) in zip(refined, intervals)]
            self.post(self.show_intervals, positions, intervals, refined, fps, len(labels))
        self.run_task("找出現時間", task)

    def show_intervals(self, positions, intervals, refined, fps, total):
        self.positions, self.intervals, self.refined, self.fps, self.total = positions, intervals, refined, fps, total
        trimmed, warned = sum(r["head"] + r["tail"] > 0 for r in refined), sum(bool(r["warn"]) for r in refined)
        self.log(f"修正頭尾：{trimmed} 個區間有縮短" + (f"；{warned} 個需要確認 (紅字)" if warned else ""))
        self.keep = [True] * len(intervals)
        self.timeline.configure(height=24 + 24 * len(positions) + 20)
        self.fill_tree()
        self.draw_timeline()
        self.nb.select(1)
        self.stage_var.set("2/3 逐格判斷：完成，請確認區間")
        if intervals:
            self.tree.selection_set("0")
            self.tree.focus("0")

    def fill_tree(self):
        self.tree.delete(*self.tree.get_children())
        for k in range(len(self.positions)):
            self.tree.tag_configure(f"p{k}", foreground=hex_color(k))
        self.tree.tag_configure("off", foreground="#aaa")
        self.tree.tag_configure("warn", foreground="#d00")
        for i, (s, e, k) in enumerate(self.intervals):
            self.tree.insert("", "end", iid=str(i), values=self.row_values(i),
                             tags=(self.row_tag(i),))
        self.update_summary()

    def row_tag(self, i):
        return "off" if not self.keep[i] else "warn" if self.refined[i]["warn"] else f"p{self.intervals[i][2]}"

    def clip_box(self, i):
        """這個區間的裁切範圍；算不出來就用整個位置的範圍。"""
        return self.refined[i]["box"] or self.positions[self.intervals[i][2]]

    def row_values(self, i):
        s, e, k = self.intervals[i]
        r = self.refined[i]
        return ("✔" if self.keep[i] else "", fmt_time(s / self.fps), fmt_time((e + 1) / self.fps),
                f"{(e - s + 1) / self.fps:.1f} 秒", f"{r['head']} / {r['tail']} 格" if r["head"] + r["tail"] else "", f"位置 {k + 1}", r["warn"])

    def update_summary(self):
        if not self.intervals:
            self.summary_var.set("尚無區間")
            return
        sel = [iv for iv, k in zip(self.intervals, self.keep) if k]
        sec = sum(e - s + 1 for s, e, _ in sel) / self.fps
        self.summary_var.set(f"要剪 {len(sel)}/{len(self.intervals)} 個區間，共 {sec / 60:.1f} 分鐘 "
                             f"(影片 {self.total / self.fps / 60:.1f} 分鐘，佔 {sec * self.fps / max(self.total, 1):.0%})")

    def draw_timeline(self):
        c = self.timeline
        c.delete("all")
        if not self.total or not self.positions:
            return
        W, pad, lane = c.winfo_width(), 90, 24
        span = max(1, W - pad - 10)
        x_of = lambda f: pad + f / self.total * span
        for k, pos in enumerate(self.positions):
            y = 10 + k * lane
            c.create_text(6, y + lane / 2, anchor="w", text=f"位置 {k + 1}", fill=hex_color(k))
            c.create_rectangle(pad, y + 4, pad + span, y + lane - 4, fill="#eee", outline="")
        for i, (s, e, k) in enumerate(self.intervals):
            y = 10 + k * lane
            c.create_rectangle(x_of(s), y + 4, max(x_of(e + 1), x_of(s) + 2), y + lane - 4,
                               fill=hex_color(k) if self.keep[i] else "#bbb", outline="", tags=(f"iv{i}",))
        y = 10 + len(self.positions) * lane
        minutes = self.total / self.fps / 60
        step = next((m for m in (1, 2, 5, 10, 15, 30, 60) if minutes / m <= 12), 120)
        for m in range(0, int(minutes) + 1, step):
            x = x_of(m * 60 * self.fps)
            c.create_line(x, y, x, y + 4, fill="#666")
            c.create_text(x, y + 6, anchor="n", text=f"{m}分", fill="#666", font=("", 8))
        sel = self.tree.selection()
        if sel:
            s, e, k = self.intervals[int(sel[0])]
            y = 10 + k * lane
            c.create_rectangle(x_of(s) - 2, y + 1, max(x_of(e + 1), x_of(s) + 2) + 2, y + lane - 1, outline="black", width=2)

    def on_timeline_click(self, event):
        for item in reversed(self.timeline.find_overlapping(event.x - 3, event.y - 3, event.x + 3, event.y + 3)):
            tag = next((t for t in self.timeline.gettags(item) if t.startswith("iv")), None)
            if tag:
                iid = tag[2:]
                self.tree.selection_set(iid)
                self.tree.focus(iid)
                self.tree.see(iid)
                return

    def on_select(self, _=None):
        sel = self.tree.selection()
        self.draw_timeline()
        if not sel or self.cap is None:
            return
        s, e, k = self.intervals[int(sel[0])]
        top, bottom, left, right = self.clip_box(int(sel[0]))      # 畫出實際的裁切範圍
        tiles = []
        for name, f in (("start", s), ("middle", (s + e) // 2), ("end", e)):
            frame = grab(self.cap, f)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            frame = frame.copy()
            cv2.rectangle(frame, (round(left * w), round(top * h)), (round(right * w), round(bottom * h)),
                          st.COLORS[k % len(st.COLORS)], max(2, w // 200))
            frame = resize_w(frame, PREVIEW_W)
            cv2.putText(frame, f"{name}  {fmt_time(f / self.fps)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(frame, f"{name}  {fmt_time(f / self.fps)}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            tiles.append(frame)
        if tiles:
            self.preview_img = tk.PhotoImage(data=png_b64(np.vstack(tiles)))
            self.preview.configure(image=self.preview_img)

    def toggle_selected(self):
        for iid in self.tree.selection():
            i = int(iid)
            self.keep[i] = not self.keep[i]
            self.tree.item(iid, values=self.row_values(i), tags=(self.row_tag(i),))
        self.update_summary()
        self.draw_timeline()

    def set_all(self, value):
        self.keep = [value] * len(self.intervals)
        self.fill_tree()
        self.draw_timeline()

    # ---------- 3. 儲存 + 剪輯 ----------
    def save_intervals(self, then_clip):
        sel = [i for i, k in enumerate(self.keep) if k]
        if not sel:
            return messagebox.showinfo("儲存", "沒有要剪的區間")
        items = [(self.intervals[i][0] + st.FRAME_START, self.intervals[i][1] + st.FRAME_START,
                  st.box_name(self.clip_box(i))) for i in sel]
        out = self.interval_file()
        if out.exists() and not messagebox.askyesno("覆蓋？", f"{out} 已經存在，要覆蓋嗎？"):
            return
        old = stale_files(self.video.parent.name, self.video.stem, items) if then_clip else []
        if old:
            if not messagebox.askyesno(
                    "舊的片段", f"這支影片有舊區間 (或舊裁切範圍) 的片段和 Phase3～5 結果，共 {len(old)} 個檔案。\n"
                                f"不移走的話，新舊片段會混在一起。\n\n要移到 {OLD_CLIPS} 再剪輯嗎？(選「否」= 先不儲存、不剪輯)"):
                return
            self.log(f"已把 {len(old)} 個舊檔案移到 {archive(old)}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(f"{s} {e} {box}\n" for s, e, box in items), encoding="utf-8")
        self.log(f"已儲存 {len(items)} 個區間 → {out}")
        if then_clip:
            self.run_task("剪輯", self.task_clip, self.video, items, then=self.after_video_done)
        else:
            self.after_video_done()

    def task_clip(self, video, items):
        """跟 03clipV3.cut_video 相同的輸出，但同一支影片的多個片段平行剪。"""
        num, n = video.parent.name, video.stem
        info = clip.video_info(video)
        fps = info[3]
        work = [(s, e, box, need) for s, e, box in items if (need := clip.todo_of(num, n, s, e, box))]
        skipped = len(items) - len(work)
        self.post(self.log, f"開始剪輯：{len(work)} 個片段" + (f" ({skipped} 個已經剪好，跳過)" if skipped else ""))
        stage = "3/3 剪輯片段"
        self.progress(stage, 0, len(work))

        def one(s, e, box, need):
            if self.stop.is_set():
                return [], False
            failed = []
            t0 = (s - clip.FRAME_START) / fps
            duration = (e - s + 1) / fps
            if "full" in need:
                out = clip.full_output(num, n, s, e)
                err = clip.run(clip.full_command(video, t0, duration, out), out)
                if err:
                    failed.append(f"{s}-{e} 全幅：{err}")
            if "crop" in need:
                out = clip.crop_output(num, n, s, e)
                try:
                    err = clip.run(clip.crop_command(video, info, box, t0, duration, out), out)
                except ValueError as exc:
                    err = str(exc)
                if err:
                    failed.append(f"{s}-{e} 裁切 ({box})：{err}")
            return failed, True

        failed, done = [], 0
        with ThreadPoolExecutor(clip.WORKERS) as ex:
            for f in as_completed([ex.submit(one, *w) for w in work]):
                errs, ran = f.result()
                failed += errs
                if ran:
                    done += 1
                    self.progress(stage, done, len(work))
        clip.update_box_log(num, n, items)
        for line in failed:
            self.post(self.log, f"  失敗 {line}")
        if self.stop.is_set():
            raise Cancelled
        msg = (f"剪輯完成：{done - len(failed)} 個成功，{len(failed)} 個失敗 (再按一次會只重做失敗的)" if failed
               else f"剪輯完成：全幅片段在 {clip.OUTPUT / num / n}，裁好的手語員片段在 {clip.KEYPOINT_OUTPUT / num / n}")
        self.post(self.log, msg)
        self.post(self.stage_var.set, "3/3 剪輯：完成")

    # ---------- 分頁 3：Phase3～5 OCR 路徑 ----------
    def load_step_parts(self):
        chosen = set(self.selected_step_parts()) if hasattr(self, "step_parts") else set()
        parts = [d.name for d in PART_VIDEOS.iterdir() if d.is_dir()] if PART_VIDEOS.is_dir() else []
        self.step_parts = sorted(parts, key=lambda p: (0, int(p)) if p.isdigit() else (1, p))
        self.step_part_list.delete(0, "end")
        for i, p in enumerate(self.step_parts):
            self.step_part_list.insert("end", p)
            if p in chosen:
                self.step_part_list.selection_set(i)
        self.refresh_steps()

    def selected_step_parts(self):
        return [self.step_parts[i] for i in self.step_part_list.curselection()]

    def refresh_steps(self):
        """在背景算每一步、每個選取的 part 已經有幾個片段的輸出 (檔案多時要一點時間)。"""
        parts = self.selected_step_parts()
        self._status_gen += 1
        gen = self._status_gen
        for s in STEPS:
            self.step_tree.set(s.key, "status", "計算中…" if parts else "")
        if not parts:
            return

        def work():
            totals = {p: len(clip_keys(PART_VIDEOS / p, ".mp4")) for p in parts}
            for s in STEPS:
                if gen != self._status_gen:
                    return
                if s.suffix is None:   # fps：每個 part 一個 csv
                    text = "  ".join(f"{p}: {'✓' if (s.out / f'fps_{p}.csv').exists() else '–'}" for p in parts)
                else:
                    text = "  ".join(f"{p}: {len(clip_keys(s.out / p, s.suffix))}/{totals[p]}" for p in parts)
                self.post(self._set_step_status, gen, s.key, text)
        threading.Thread(target=work, daemon=True).start()

    def _set_step_status(self, gen, key, text):
        if gen == self._status_gen:
            self.step_tree.set(key, "status", text)

    def toggle_step(self):
        for key in self.step_tree.selection():
            self.step_use[key] = not self.step_use[key]
            self.step_tree.set(key, "use", "✓" if self.step_use[key] else "")

    def set_steps(self, value):
        for key in self.step_use:
            self.step_use[key] = value
            self.step_tree.set(key, "use", "✓" if value else "")

    def start_steps(self):
        parts = self.selected_step_parts()
        steps = [s for s in STEPS if self.step_use[s.key]]
        if not parts:
            return messagebox.showinfo("執行步驟", "請先在左邊選 part")
        if not steps:
            return messagebox.showinfo("執行步驟", "請先勾選要跑的步驟")
        if any(s.key == "gemini" for s in steps) and "GEMINI_API_KEY" not in api_keys.read_keys():
            api_keys.create_template()
            return messagebox.showerror("Gemini", "沒有 Gemini 金鑰，Gemini 那一步會失敗。\n"
                                                  f"請填在 {api_keys.KEY_FILE} 的 GEMINI_API_KEY= 後面，存檔後再按一次，"
                                                  "或取消勾選那一步。")
        crop = any(s.key == "crop" for s in steps)
        if crop and not self.check_regions(parts):
            return
        old = self.ask_old_outputs(parts, steps)
        if old is None or (not old and crop and not self.confirm_recrop(parts)):
            return
        if old:
            try:
                self.log(f"舊結果已移到 {archive(old)}")
            except OSError as exc:
                self.refresh_steps()
                return messagebox.showerror("移動舊結果", f"移到一半失敗，沒有開始執行：\n{exc}\n\n可能有檔案正被其他程式開著，"
                                                         f"關掉後再按一次。已經移走的在 {OLD_CLIPS}")
        self.log(f"要對 part {','.join(parts)} 依序執行：" + " → ".join(s.label for s in steps))
        self.run_task("後續處理", self.task_steps, parts, steps, then=self.refresh_steps)

    def open_regions(self):
        parts = self.selected_step_parts()
        if not parts:
            return messagebox.showinfo("設定字幕區間", "請先在左邊選 part")
        videos = [(p, n, clips) for p in parts for n, clips in cropper.list_videos(p).items()]
        if not videos:
            return messagebox.showinfo("設定字幕區間", "選取的 part 裡沒有片段")
        RegionPicker(self, videos)

    def ask_old_outputs(self, parts, steps):
        """勾選的步驟已經有舊結果時，問要不要先移走。→ 要移走的路徑 ([] = 不移，None = 取消執行)"""
        keys = {s.key for s in steps}
        ocr_source = PART_VIDEOS if "crop" in keys else P3 / "01frames_crop"
        pose_source = clip.KEYPOINT_OUTPUT if "keypoint" in keys else P4 / "Keypoint_output" / "02combined"
        old, lines, lost = [], [], set()
        for p in parts:
            sources = {root: clip_keys(root / p, "") for root in {ocr_source, pose_source}}
            for s in steps:
                paths = step_outputs(s, p)
                if not paths:
                    continue
                old += paths
                if s.suffix is None:
                    lines.append(f"part {p}  {s.label}")
                    continue
                clips = clip_keys(s.out / p, s.suffix)
                lines.append(f"part {p}  {s.label}：{len(clips)} 個片段")
                lost |= {(p, *c) for c in clips - sources[ocr_source if s.phase == "Phase3" else pose_source]}
        if not old:
            return []
        text = "勾選的步驟已經有舊結果：\n" + "\n".join(lines[:15]) + (f"\n…共 {len(lines)} 項" if len(lines) > 15 else "")
        if lost:
            text += (f"\n\n注意：其中 {len(lost)} 個片段已經沒有來源檔案，移走後不會重新產生"
                     f" (例如 {'、'.join('/'.join(c) for c in sorted(lost)[:2])})。")
        answer = messagebox.askyesnocancel(
            "已經有舊結果", text + f"\n\n要先移到 {OLD_CLIPS}，再從頭執行嗎？\n\n"
            "是：移走舊結果，全部重做" + (" (Gemini 會重新辨識，會再用到額度)" if "gemini" in keys else "") + "\n"
            "否：留著，接著跑 (有些步驟會跳過做過的片段，其他會直接覆蓋)\n取消：不執行",
            default=messagebox.NO)
        return None if answer is None else old if answer else []

    def check_regions(self, parts):
        """裁字幕之前：每支影片的區間都設定了嗎？→ 可不可以開始"""
        missing = [f"{p}/{n}" for p in parts for n in cropper.plan(p)[0]]
        if missing:
            names = "、".join(missing[:10]) + ("…" if len(missing) > 10 else "")
            if messagebox.askyesno("字幕區間", f"有 {len(missing)} 支影片還沒設定字幕區間：\n{names}\n\n現在設定嗎？\n"
                                               "(字幕以前就裁好、不用重裁的話，取消勾選「裁出字幕」)"):
                self.open_regions()
            return False
        return True

    def confirm_recrop(self, parts):
        """舊結果留著時：區間改過的片段會重裁並覆蓋，先問一下。→ 可不可以開始"""
        redo = sum(cropper.out_file(p, n, c.stem).exists() for p in parts for n, c, _ in cropper.plan(p)[1])
        return not redo or messagebox.askyesno(
            "重新裁切", f"有 {redo} 個片段以前裁過，但區間和現在設定的不同，會重新裁切並覆蓋。\n"
                        "它們的 EasyOCR、Gemini 結果會移到 OCR_output/_old_region/，之後要重新辨識 (Gemini 會再用到額度)。\n\n要繼續嗎？")

    def task_steps(self, parts, steps):
        try:
            for i, s in enumerate(steps, 1):
                title = f"[{i}/{len(steps)}] {s.label}"
                self.post(self.log, f"===== {title}：{s.script.relative_to(DP).as_posix()}  part {','.join(parts)} =====")
                self.progress(title, 0, 1)
                if s.mode == "notebook":
                    self.run_script(title, [sys.executable, "-c", NB_RUNNER, str(s.script), ",".join(parts)])
                elif s.mode == "single":
                    for p in parts:
                        self.run_script(f"{title} (part {p})", [sys.executable, str(s.script)], p)
                else:
                    self.run_script(title, [sys.executable, str(s.script)], ",".join(parts))
                self.post(self.refresh_steps)
        finally:
            self.post(self.refresh_steps)
        self.post(self.stage_var.set, f"後續處理：完成 (part {','.join(parts)})")
        self.post(self.log, "後續處理：全部步驟完成")

    def run_script(self, title, argv, answer=None):
        """執行一支程式：answer 當成 input() 的回答；tqdm 進度條接到視窗下方，其他輸出寫進訊息框。"""
        if self.stop.is_set():
            raise Cancelled
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen(argv, cwd=REPO, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.proc = proc
        try:
            proc.stdin.write(f"{answer or ''}\n".encode("utf-8"))
            proc.stdin.close()
        except OSError:
            pass

        def watch():   # 按「停止」就結束整個程序樹
            while proc.poll() is None:
                if self.stop.wait(0.2):
                    kill_tree(proc)
                    return
        threading.Thread(target=watch, daemon=True).start()

        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        state = {"main": None, "sub": ""}
        buf = ""
        try:
            while True:
                chunk = proc.stdout.read1(4096)
                if not chunk:
                    break
                buf += decoder.decode(chunk)
                parts = re.split(r"(\r|\n)", buf)
                buf = parts.pop()   # 最後一段可能還沒寫完
                for seg, sep in zip(parts[::2], parts[1::2]):
                    self._script_line(title, ANSI_RE.sub("", seg), sep == "\n", state)
            buf += decoder.decode(b"", final=True)
            if buf:
                self._script_line(title, ANSI_RE.sub("", buf), True, state)
            proc.wait()
        finally:
            self.proc = None
        if self.stop.is_set():
            raise Cancelled
        if proc.returncode != 0:
            raise RuntimeError(f"{title} 失敗 (結束碼 {proc.returncode})，錯誤訊息在下方的訊息框")

    def _script_line(self, title, seg, newline, state):
        m = TQDM_RE.match(seg)
        if not m:
            if seg.strip():
                self.post(self.log, seg.rstrip())
            return
        desc, n, total = m[1].strip(), int(m[3]), int(m[4])
        if seg[:1].isspace() and state["main"] is not None:   # 縮排的是副進度條 (例如 EasyOCR 的粗掃 / 細掃)
            state["sub"] = f"{desc} {n}/{total}"
        else:
            state["main"] = (desc, n, total)
            if newline and n >= total:
                self.post(self.log, f"{desc}：{n}/{total}")
        desc, n, total = state["main"]
        stage = f"{title}：{desc}" + (f"｜{state['sub']}" if state["sub"] else "")
        self.progress(stage, n, total)


if __name__ == "__main__":
    App().mainloop()
