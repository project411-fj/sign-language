"""從新聞片段讀出「字幕」(不要標題)，給 Phase2 的 STT 結果當修正參考。

畫面下方的文字有三種，只留下字幕：
    字幕      跟著主播說話一句一句換，字比較小，可能一行或兩行          → 留下
    標題      這則新聞的大標，字比較大、比較粗，整則新聞 (幾十秒) 都不變   → 丟掉 (另外存一份 _title.csv 當參考)
    地點標籤  例如新聞畫面左下角的「台東」，只有兩三個字                → 丟掉

判斷標題的方式 (符合任一個就是標題)：
    1. 同一個畫面裡有兩種字的大小，比較大的那行 (大 TITLE_RATIO 倍以上) 是標題
    2. 字的高度 >= TITLE_MIN_H (佔畫面高度的比例)
    3. 同樣的文字在同一個位置連續出現 >= TITLE_MIN_SEC 秒 (字幕幾秒就換，標題整則新聞都不變)

輸入：Data Preparation/videos/part_videos/<part>/<n>/<start>_<end>.mp4 (03clipV3.py 的全幅片段；
      03clipV2_13~.py 的 <n>/<範圍>/<start>_<end>.mp4 也讀得到)
輸出：STT_check/output/<part>/<n>/<start>_<end>.csv         字幕 (欄位 start, end, text，單位秒，跟 context_breeze 相同)
      STT_check/output/<part>/<n>/<start>_<end>_title.csv   標題 (同樣格式，參考用)

執行後輸入 part：「13」、「13,14」或「all」。已經有輸出的片段會跳過。
"""
import csv
import re
import subprocess
import threading
from collections import Counter, deque
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path

import easyocr
import numpy as np
from tqdm import tqdm

# ========== 設定 ==========
INPUT_ROOT = Path("Data Preparation/videos/part_videos")
OUTPUT_ROOT = Path(__file__).resolve().parent / "output"
SKIP_EXISTING = True

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
GPU = True             # True：影片在 NVIDIA 顯卡上解碼、裁切、縮放，EasyOCR 也用顯卡

# 要讀的區域 (佔畫面的比例)：畫面下方的字幕條，左邊避開「手語新聞」的標誌
TOP, BOTTOM, LEFT, RIGHT = 0.70, 1.00, 0.27, 1.00
FRAME_WIDTH = 1280     # 先把整個畫面當作縮放成這個寬度再裁 (下面的高度比例都是用這個大小量的)
SAMPLE_SEC = 0.5       # 每幾秒讀一格
BATCH = 16             # EasyOCR 一次讀幾格

MIN_CONF = 0.3         # EasyOCR 信心值低於這個的文字丟掉
MIN_CHARS = 4          # 少於這麼多字的行丟掉 (地點標籤，例如「台東」)
MIN_LINE_H = 0.065     # 字的高度 (佔畫面高度) 低於這個的行丟掉 (地點標籤、小字)
TITLE_RATIO = 1.12     # 同一個畫面裡，比最小的字大這麼多倍的行是標題
TITLE_MIN_H = 0.086    # 字的高度 >= 這個就是標題 (量到的：字幕約 0.075~0.078，標題約 0.090)
TITLE_MIN_SEC = 12     # 同樣的文字在同一個位置連續出現這麼久就是標題
SAME_TEXT = 0.8        # 兩段文字相似度 >= 這個就當作同一句 (合併字幕用)
SAME_TITLE = 0.9       # 判斷「文字一直不變」時用比較嚴的相似度 (相鄰兩句字幕可能只差幾個字)
MIN_SEG_SEC = 1.0      # 字幕出現不到這麼久就當作雜訊丟掉

BOX_RE = re.compile(r"\d+(\.\d+)?(_\d+(\.\d+)?){3}")
CJK = re.compile(r"[一-鿿]")


# ---------------------------------------------------------------- 讀影片 (只讀字幕條那一塊，每 SAMPLE_SEC 秒一格)
def video_info(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_name,width,height,r_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip().split(",")
    return out[0], int(out[1]), int(out[2]), Fraction(out[3])


def read_band(video):
    """依序產生 (第幾格, 字幕條畫面 BGR)。畫面已縮放成「整個畫面寬 FRAME_WIDTH」的大小。"""
    codec, w, h, fps = video_info(video)
    every = max(1, round(float(fps) * SAMPLE_SEC))
    y1, y2 = int(h * TOP) // 2 * 2, min(h, (int(h * BOTTOM) + 1) // 2 * 2)
    x1, x2 = int(w * LEFT) // 2 * 2, min(w, (int(w * RIGHT) + 1) // 2 * 2)
    scale = FRAME_WIDTH / w
    ow, oh = max(2, round((x2 - x1) * scale / 2) * 2), max(2, round((y2 - y1) * scale / 2) * 2)
    select = f"select=not(mod(n\\,{every}))," if every > 1 else ""
    if GPU:
        decode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-c:v", f"{codec}_cuvid",
                  "-crop", f"{y1}x{h - y2}x{x1}x{w - x2}"]
        vf = (f"{select}scale_cuda=w={ow}:h={oh}:interp_algo=bicubic,hwdownload,format=nv12,"
              "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
    else:
        decode = []
        vf = f"{select}crop={x2 - x1}:{y2 - y1}:{x1}:{y1},scale={ow}:{oh}:flags=bicubic"
    cmd = [FFMPEG, "-nostdin", "-loglevel", "error", *decode, "-i", str(video), "-an",
           "-vf", vf + ",setpts=N", "-fps_mode", "passthrough", "-enc_time_base", "demux",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    size = ow * oh * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=size * 4)
    errors = deque(maxlen=10)
    drain = threading.Thread(target=lambda: errors.extend(l.decode("utf-8", "replace").rstrip() for l in proc.stderr),
                             daemon=True)
    drain.start()                                    # 錯誤訊息邊跑邊讀，避免管道塞滿卡住
    meta = {"fps": fps, "every": every, "top": y1 * scale, "frame_h": h * scale}
    finished = False
    try:
        k = 0
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                break
            yield meta, k * every, np.frombuffer(data, np.uint8).reshape(oh, ow, 3)
            k += 1
        finished = True
    finally:
        if not finished:
            proc.kill()
        proc.stdout.close()
        code = proc.wait()
        drain.join(timeout=5)
        if finished and code != 0:
            raise RuntimeError(f"ffmpeg 讀取 {video} 失敗：\n" + "\n".join(errors))


# ---------------------------------------------------------------- 一格裡的文字行
def lines_of(result, meta):
    """EasyOCR 的結果 → [{"y": 中心高度, "h": 字高, "x": 左邊, "text": 文字}, ...] (高度都是佔整個畫面的比例)。
    同一行的好幾個框 (中心高度差不到半個字高) 由左到右接起來。"""
    boxes = []
    for box, text, conf in result:
        text = text.strip()
        if conf < MIN_CONF or not text:
            continue
        ys, xs = [p[1] for p in box], [p[0] for p in box]
        boxes.append({"y": (meta["top"] + (min(ys) + max(ys)) / 2) / meta["frame_h"],
                      "h": (max(ys) - min(ys)) / meta["frame_h"], "x": min(xs), "text": text})
    boxes.sort(key=lambda b: b["y"])
    lines = []
    for b in boxes:
        if lines and abs(b["y"] - lines[-1]["y"]) < lines[-1]["h"] / 2:
            line = lines[-1]
            line["parts"].append(b)
            line["h"] = max(line["h"], b["h"])
        else:
            lines.append({"y": b["y"], "h": b["h"], "parts": [b]})
    for line in lines:
        line["text"] = " ".join(p["text"] for p in sorted(line["parts"], key=lambda p: p["x"]))
        line["x"] = min(p["x"] for p in line["parts"])
        del line["parts"]
    return [l for l in lines if len(CJK.findall(l["text"])) >= MIN_CHARS and l["h"] >= MIN_LINE_H]


def similar(a, b):
    return SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()


def mark_titles(samples, sample_sec):
    """samples = [[行, ...], ...] (每格的文字行) → 每一行加上 "title": True/False。"""
    # 1、2：大小
    for lines in samples:
        smallest = min((l["h"] for l in lines), default=0)
        for l in lines:
            l["title"] = l["h"] >= TITLE_MIN_H or (len(lines) > 1 and l["h"] >= TITLE_RATIO * smallest)
    # 3：同樣的文字在同一個位置待很久
    tracks = []                                      # [{"text", "y", "first", "last", "lines"}]
    for k, lines in enumerate(samples):
        for l in lines:
            t = next((t for t in tracks if k - t["last"] <= 2 and abs(t["y"] - l["y"]) < 0.03
                      and similar(t["text"], l["text"]) >= SAME_TITLE), None)
            if t is None:
                tracks.append({"text": l["text"], "y": l["y"], "first": k, "last": k, "lines": [l]})
            else:
                t["last"] = k
                t["lines"].append(l)
        tracks = [t for t in tracks if k - t["last"] <= 2 or (t["last"] - t["first"]) * sample_sec >= TITLE_MIN_SEC]
        for t in tracks:
            if (t["last"] - t["first"]) * sample_sec >= TITLE_MIN_SEC:
                for l in t["lines"]:
                    l["title"] = True


def segments(texts, times, end_time):
    """每格的文字 (None = 沒有) → [(開始秒, 結束秒, 文字), ...]：相鄰而且相似的格合併，文字取出現最多次的版本。"""
    segs = []
    for i, text in enumerate(texts):
        if text is None:
            continue
        if segs and segs[-1]["last"] == i - 1 and similar(text, segs[-1]["prev"]) >= SAME_TEXT:
            segs[-1]["last"], segs[-1]["prev"] = i, text
            segs[-1]["count"][text] += 1
        else:
            segs.append({"first": i, "last": i, "prev": text, "count": Counter([text])})
    out = []
    for s in segs:
        start = times[s["first"]]
        end = times[s["last"] + 1] if s["last"] + 1 < len(times) else end_time
        if end - start >= MIN_SEG_SEC:
            out.append((start, end, s["count"].most_common(1)[0][0]))
    return out


def write_csv(path, segs):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.csv")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "text"])
        for s, e, t in segs:
            writer.writerow([f"{s:.3f}", f"{e:.3f}", t])
    temp.replace(path)


# ---------------------------------------------------------------- 主程式
def clip_number(video):
    parent = video.parent
    return parent.parent.name if BOX_RE.fullmatch(parent.name) else parent.name


def list_clips(part_dir):
    clips = list(part_dir.glob("*/*.mp4")) + [p for p in part_dir.glob("*/*/*.mp4") if BOX_RE.fullmatch(p.parent.name)]
    clips = [p for p in clips if re.fullmatch(r"\d+_\d+", p.stem)]
    return sorted(clips, key=lambda p: (int(clip_number(p)), p.stem))


def process(reader, video, out, out_title, bar):
    samples, times, meta = [], [], None
    frames = []

    def flush():
        for (m, _, _), result in zip(frames, reader.readtext_batched([f for _, _, f in frames], batch_size=BATCH)):
            samples.append(lines_of(result, m))
        frames.clear()

    for m, frame_no, band in read_band(video):
        meta = m
        times.append(frame_no / float(m["fps"]))
        frames.append((m, frame_no, band))
        if len(frames) == BATCH:
            flush()
        bar.update()
    if frames:
        flush()
    if meta is None:
        raise RuntimeError("讀不到畫面")
    sample_sec = meta["every"] / float(meta["fps"])
    end_time = times[-1] + sample_sec
    mark_titles(samples, sample_sec)

    def joined(lines, title):
        picked = [l["text"] for l in sorted(lines, key=lambda l: l["y"]) if l["title"] == title]
        return " ".join(picked) if picked else None

    subs = segments([joined(ls, False) for ls in samples], times, end_time)
    titles = segments([joined(ls, True) for ls in samples], times, end_time)
    write_csv(out_title, titles)
    write_csv(out, subs)                                # 字幕最後寫：有它就表示這個片段做完了
    return len(subs), len(titles)


def parse_parts(answer, root):
    answer = answer.strip()
    if answer.lower() == "all":
        return sorted((p.name for p in root.iterdir() if p.is_dir()), key=lambda x: (len(x), x))
    return [p.strip() for p in answer.split(",") if p.strip()]


def main():
    parts = parse_parts(input("part (例如 13、13,14 或 all): "), INPUT_ROOT)
    if not parts:
        print("沒有輸入 part")
        return
    reader = easyocr.Reader(["ch_tra"], gpu=GPU, verbose=False)
    for part in parts:
        clips = list_clips(INPUT_ROOT / part) if (INPUT_ROOT / part).is_dir() else []
        jobs = []
        for v in clips:
            out = OUTPUT_ROOT / part / clip_number(v) / f"{v.stem}.csv"
            if not (SKIP_EXISTING and out.exists()):
                jobs.append((v, out, out.with_name(f"{v.stem}_title.csv")))
        print(f"\npart {part}：共 {len(clips)} 個片段，{len(clips) - len(jobs)} 個已經做過 (跳過)，這次處理 {len(jobs)} 個")
        failed, n_sub, n_title = [], 0, 0
        for k, (video, out, out_title) in enumerate(jobs, 1):
            with tqdm(desc=f"  [{k}/{len(jobs)}] {clip_number(video)}/{video.stem}", unit="格", leave=False) as bar:
                try:
                    a, b = process(reader, video, out, out_title, bar)
                    n_sub, n_title = n_sub + a, n_title + b
                except Exception as exc:
                    failed.append((video, exc))
        print(f"part {part} 完成：字幕 {n_sub} 句、標題 {n_title} 個 → {OUTPUT_ROOT / part}")
        for video, exc in failed:
            print(f"  失敗 {video.as_posix()}：{exc}")


if __name__ == "__main__":
    main()
