"""把每一格畫面的「字幕」裁下來 (不含標題)，給 02EasOCR/01EasOCR.py 逐格 OCR。
功能和 crop_text.py 相同，給字幕位置不固定的 part (13、14…) 用。

crop_text.py 用固定的位置 (畫面下方 80.5%~88%) 裁字幕；part 13 以後字幕的位置會變：
    主播畫面  一行字幕，在標題正上方
    新聞畫面  兩行字幕，上面有時還有一行受訪者名條
所以先找出每一句字幕的框，再裁切：
    1. 找框：用 STT_check/subtitle_ocr.py 的方法，每 SAMPLE_SEC 秒 OCR 一格，分出字幕和標題
       (標題：字比較大或同樣的文字待很久；地點標籤：字太少；DROP_TEXT 的行例如日期也不要)，相同的字幕合併成一句，
       每一句的框 = 這句字幕在各格裡的文字框聯集 (不含標題)
    2. 裁切：每個片段裁一個固定大小的區域 (所有字幕框的聯集，01EasOCR 一次送一批，圖要一樣大)，
       每一格只留下「當時那句字幕」的框，其他地方 (標題、背景) 塗黑；沒有字幕的格整張黑

輸入：Data Preparation/videos/part_videos/<part>/<n>/<start>_<end>.mp4 (也讀 <n>/<範圍>/<start>_<end>.mp4)
輸出：01frames_crop/<part>/<n>/<start>_<end>_frames.mp4   裁好的每一格存成一支影片 (第 k 格 = crop_text.py 的 frame_00000k.jpg)
          存成一格一張 jpg 的話 part 13 要約 95 GB；塗黑的地方多、同一句字幕又好幾秒不變，存成影片只要約 1 GB。
          02EasOCR/01EasOCR.py 和 04pick_frames.py 讀得懂 <start>_<end>_frames.mp4，也照樣讀 jpg 資料夾。
      01frames_crop/subtitle_boxes/<part>/<n>/<start>_<end>.json     找到的字幕框 (中斷後重跑不用再 OCR；也方便檢查)

執行後輸入 part：「13」、「13,14」或「all」。從 repo 根目錄執行 (和 crop_text.py 一樣)。
已經做完的片段會跳過；之後照舊流程跑 02EasOCR/01EasOCR.py → 02merge_frames.py → 03smooth_merged.py → ...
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
import subtitle_ocr as so   # noqa: E402  找字幕框的方法、參數 (TOP/LEFT、標題判斷…) 都沿用它的

# ========== 設定 ==========
INPUT_ROOT = Path("Data Preparation") / "videos" / "part_videos"
OUTPUT_ROOT = Path("Data Preparation") / "Phase3-OCR" / "01frames_crop"   # <part>/<n>/<start>_<end>_frames.mp4
BOX_ROOT = OUTPUT_ROOT / "subtitle_boxes"                                  # <part>/<n>/<start>_<end>.json

FFMPEG = "ffmpeg"
GPU = True           # True：解碼、裁切在 NVIDIA 顯卡上 (EasyOCR 是否用顯卡看 subtitle_ocr.py 的 GPU)
SCALE = 1            # 放大倍數；part 13 是 1080p，字幕字高約 50 像素，不用放大 (crop_text.py 是 2)
CRF = 18             # 影片品質 (x264 的 crf，越小越好；18 幾乎看不出差別)
PAD_X = 6            # 字幕框左右多留幾個像素 (字幕條畫面的像素，畫面寬 1280 時)
PAD_Y = 2            # 上下多留幾個像素 (多留的邊不會超過相鄰的標題)
DROP_TEXT = re.compile(r"^\s*日期")   # 不是字幕的行 (例如每集開頭的「日期 115年 9 月30日」)
MARGIN = so.SAMPLE_SEC   # 字幕實際換句的時間在兩個取樣格之間：每句的框往前後多用這麼多秒，換句時兩句的框都留


# ---------------------------------------------------------------- 1. 找字幕框
def band_geometry(w, h):
    """subtitle_ocr.read_band 讀的字幕條在原畫面的位置和縮放比例 (算法和 read_band 相同)。"""
    y1, y2 = int(h * so.TOP) // 2 * 2, min(h, (int(h * so.BOTTOM) + 1) // 2 * 2)
    x1, x2 = int(w * so.LEFT) // 2 * 2, min(w, (int(w * so.RIGHT) + 1) // 2 * 2)
    scale = so.FRAME_WIDTH / w
    ow, oh = max(2, round((x2 - x1) * scale / 2) * 2), max(2, round((y2 - y1) * scale / 2) * 2)
    return x1, y1, ow / (x2 - x1), oh / (y2 - y1)


def find_boxes(reader, video, bar):
    """→ {"fps", "width", "height", "subs": [{"start", "end", "text", "box": [x1, y1, x2, y2]}]} (box 是原畫面像素)"""
    samples, times, frames, meta = [], [], [], None

    def flush():
        for (m, f), result in zip(frames, reader.readtext_batched([f for _, f in frames], batch_size=so.BATCH)):
            samples.append(so.lines_of(result, m))
        frames.clear()

    for m, frame_no, band in so.read_band(video):
        meta = m
        times.append(frame_no / float(m["fps"]))
        frames.append((m, band))
        if len(frames) == so.BATCH:
            flush()
        bar.update()
    if frames:
        flush()
    if meta is None:
        raise RuntimeError("讀不到畫面")
    sample_sec = meta["every"] / float(meta["fps"])
    so.mark_titles(samples, sample_sec)

    def joined(lines):
        picked = [l["text"] for l in sorted(lines, key=lambda l: l["y"]) if not l["title"]]
        return " ".join(picked) if picked else None

    texts = [joined(ls) for ls in samples]
    subs = so.segments(texts, times, times[-1] + sample_sec)

    _, w, h, fps = so.video_info(video)
    bx, by, sx, sy = band_geometry(w, h)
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
        for t in titles:                                  # 不要切到上下相鄰的標題
            # EasyOCR 的框比字大，字幕框和標題框常常重疊 (例如字幕框下緣 82、標題框上緣 74)；
            # 重疊時在兩個框的邊中間切開 (實際量到的就是字幕條和標題條的分界)
            if (t[1] + t[3]) / 2 > mid:                   # 標題在下面
                y2 = min(y2, (bottom + t[1]) / 2 if t[1] < bottom else t[1])
            else:                                         # 標題在上面
                y1 = max(y1, (top + t[3]) / 2 if t[3] > top else t[3] + 1)
        box = [max(0, int(bx + x1 / sx)), max(0, int(by + y1 / sy)),
               min(w, int(np.ceil(bx + x2 / sx))), min(h, int(np.ceil(by + y2 / sy)))]
        out.append({"start": round(start, 3), "end": round(end, 3), "text": text, "box": box})
    return {"fps": str(fps), "width": w, "height": h, "subs": out}


# ---------------------------------------------------------------- 2. 裁切每一格
def read_frames(video, codec, w, h, region):
    """依序產生裁切 (和放大) 後的每一格 BGR 畫面。region = (x1, y1, x2, y2)，座標都是偶數。"""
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
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    size = ow * oh * 3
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
            yield np.frombuffer(data, np.uint8).reshape(oh, ow, 3)
        finished = True
    finally:
        if not finished:
            proc.kill()
        proc.stdout.close()
        code = proc.wait()
        drain.join(timeout=5)
        if finished and code != 0:
            raise RuntimeError(f"ffmpeg 讀取 {video} 失敗：\n" + "\n".join(errors))


def crop_frames(video, info, out_path, bar):
    """裁切、塗黑後存成 out_path (mp4)。→ 寫了幾格"""
    w, h = info["width"], info["height"]
    subs = info["subs"]
    # 裁切區域：所有字幕框的聯集，邊界往外擴到偶數 (GPU 的 NV12 格式和 yuv420p 影片都要求)
    x1 = min(s["box"][0] for s in subs) // 2 * 2
    y1 = min(s["box"][1] for s in subs) // 2 * 2
    x2 = min(w, (max(s["box"][2] for s in subs) + 1) // 2 * 2)
    y2 = min(h, (max(s["box"][3] for s in subs) + 1) // 2 * 2)
    # 每句的框換成裁切後畫面的座標
    spans = [(s["start"] - MARGIN, s["end"] + MARGIN,
              ((s["box"][0] - x1) * SCALE, (s["box"][1] - y1) * SCALE,
               (s["box"][2] - x1) * SCALE, (s["box"][3] - y1) * SCALE)) for s in subs]

    fps = Fraction(info["fps"])
    codec = so.video_info(video)[0]
    ow, oh = (x2 - x1) * SCALE, (y2 - y1) * SCALE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temp = out_path.with_name(out_path.stem + ".tmp.mp4")
    enc = subprocess.Popen(
        [FFMPEG, "-nostdin", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}", "-framerate", str(fps), "-i", "pipe:0",
         "-c:v", "libx264", "-preset", "fast", "-crf", str(CRF), "-pix_fmt", "yuv420p",
         "-fps_mode", "passthrough", str(temp)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    errors = deque(maxlen=10)
    drain = threading.Thread(target=lambda: errors.extend(l.decode("utf-8", "replace").rstrip() for l in enc.stderr),
                             daemon=True)
    drain.start()

    n = 0
    first = 0                                            # spans 依時間排序；first 之前的都已經過了
    try:
        for n, frame in enumerate(read_frames(video, codec, w, h, (x1, y1, x2, y2)), 1):
            t = (n - 1) / float(fps)
            while first < len(spans) and spans[first][1] <= t:
                first += 1
            masked = np.zeros_like(frame)                # 沒有字幕的格整張黑
            for s, e, (bx1, by1, bx2, by2) in spans[first:first + 3]:
                if s <= t < e:
                    masked[by1:by2, bx1:bx2] = frame[by1:by2, bx1:bx2]
            enc.stdin.write(masked.tobytes())
            bar.update()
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


def main():
    parts = so.parse_parts(input("part (例如 13、13,14 或 all): "), INPUT_ROOT)
    if not parts:
        print("沒有輸入 part")
        return
    reader = None
    for part in parts:
        clips = so.list_clips(INPUT_ROOT / part) if (INPUT_ROOT / part).is_dir() else []
        print(f"\npart {part}：共 {len(clips)} 個片段")
        failed, no_sub, skipped, total = [], [], 0, 0
        for k, video in enumerate(clips, 1):
            n = so.clip_number(video)
            box_path = BOX_ROOT / part / n / f"{video.stem}.json"
            out_path = OUTPUT_ROOT / part / n / f"{video.stem}_frames.mp4"
            info = load_json(box_path)
            if info and "frames" in info and out_path.exists():
                skipped += 1                         # 已經做完
                continue
            name = f"  [{k}/{len(clips)}] {n}/{video.stem}"
            try:
                if info is None:                     # 還沒找過字幕框
                    if reader is None:
                        import easyocr
                        reader = easyocr.Reader(["ch_tra"], gpu=so.GPU, verbose=False)
                    with tqdm(desc=name + " 找字幕", unit="格", leave=False) as bar:
                        info = find_boxes(reader, video, bar)
                    box_path.parent.mkdir(parents=True, exist_ok=True)
                    box_path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
                if not info["subs"]:
                    no_sub.append(video)
                    continue
                with tqdm(desc=name + " 裁切", unit="格", leave=False) as bar:
                    info["frames"] = crop_frames(video, info, out_path, bar)
                box_path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
                total += info["frames"]
            except Exception as exc:
                failed.append((video, exc))
        print(f"part {part} 完成：{skipped} 個已經做過 (跳過)，這次裁了 {total} 格 → {OUTPUT_ROOT / part}")
        for video in no_sub:
            print(f"  沒找到字幕 (沒有輸出) {video.as_posix()}")
        for video, exc in failed:
            print(f"  失敗 {video.as_posix()}：{exc}")


if __name__ == "__main__":
    main()
