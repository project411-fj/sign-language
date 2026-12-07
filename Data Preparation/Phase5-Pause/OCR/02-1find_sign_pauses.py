"""OCR 版第 2-1 步：把每句頭尾「畫面中沒有人」的 frame 去掉。

02find_sign_pauses.py 只看動作能量找切點；人不在畫面時動作能量很低，會被當成「靜止」，
而且句首切點最多只能離字幕錨點 2 秒，所以像「0~5 秒沒有人、字幕從 0 秒開始」時，
第一句會帶進一大段沒有人的 frame。這支在 02 之後、03split_npy.py 之前執行：
    - 句首往後推到第一個「有人」的 frame，句尾往前收到最後一個「有人」的 frame
    - 「有人」= YOLO pose 或 MediaPipe 左右手任一偵測到，且連續至少 MIN_PRESENT_RUN 秒 (避免單格誤判)
    - 整句都沒有人的句子直接刪掉 (03split_npy.py 就不會切出這段)
直接覆寫 output/02pause/ 的 .txt (格式不變)；重跑結果一樣，可以重複執行。
只處理 OCR 路徑的 part；STT 路徑的 part (part_videos 裡有範圍資料夾的 part) 會跳過。
執行後輸入 part：「3」、「3,6,8」或「all」(02pause 底下 OCR 路徑的 part)。
"""
import csv
import re
from pathlib import Path

import numpy as np
from tqdm import tqdm

# ================================================================ 路徑設定 (後面會再接 /<part>)
NPY_DIR = r"Data Preparation\Phase4-Keypoint\Keypoint_output\02combined"
PAUSE_DIR = r"Data Preparation\Phase5-Pause\output\02pause"        # 02find_sign_pauses.py 的 OUT_DIR，讀完直接覆寫
FPS_CSV = r"Data Preparation\Phase5-Pause\output\01fps"            # 裡面是 fps_<part>.csv
PART_VIDEOS_DIR = r"Data Preparation\videos\part_videos"           # 用來判斷是不是 STT 路徑的 part

# ================================================================ 參數設定
TXT_SUFFIX = "_frames"     # 000600_001507.npy -> 000600_001507_frames.txt
MIN_PRESENT_RUN = 0.2      # 連續偵測到人至少幾秒才算「有人」
FRAME_OFFSET = 0           # .txt 的 frame 編號 + FRAME_OFFSET = .npy 的列索引

# ---------------------------------------------------------------- 特徵位置 (跟 02find_sign_pauses.py 一樣)
HAND_FLAGS = slice(126, 128)   # 左手、右手是否存在
POSE_FLAG = 155                # YOLO pose 是否存在

LINE_RE = re.compile(r"^\s*(\d+)\s*[~～\-–—]\s*(\d+)\s*[:：]?\s*(.*?)\s*$")
BOX_RE = re.compile(r"\d+(\.\d+)?(_\d+(\.\d+)?){3}")   # STT 路徑的範圍資料夾，例如 0.20_0.73_0.10_0.33


def is_stt_part(part):
    """跟 STT/02find_sign_pauses.py 的判斷一樣：有範圍資料夾或 crop_boxes.csv 的是 STT 路徑。"""
    root = Path(PART_VIDEOS_DIR) / part
    return any((d.is_dir() and BOX_RE.fullmatch(d.name)) or d.name == "crop_boxes.csv" for d in root.glob("*/*"))


def load_fps_table(csv_path):
    """{子資料夾/檔名: fps}，1/000600_001507_upper_body.mp4 -> 1/000600_001507"""
    with csv_path.open(encoding="utf-8-sig") as f:
        return {
            Path(row["filename"]).with_suffix("").as_posix().removesuffix("_upper_body"): float(row["fps"])
            for row in csv.DictReader(f)
        }


def presence(arr, min_run):
    """長度 T 的 bool：pose 或任一手被偵測到，且所在的連續段至少 min_run 格。"""
    raw = (arr[:, POSE_FLAG] > 0.5) | (arr[:, HAND_FLAGS] > 0.5).any(axis=1)
    out = np.zeros_like(raw)
    edges = np.diff(np.r_[0, raw.astype(np.int8), 0])
    for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if e - s >= min_run:
            out[s:e] = True
    return out


def trim_file(npy_path, txt_path, fps):
    """回傳 (裁過的句數, 刪掉的句數)；有變動才覆寫 .txt。"""
    arr = np.load(npy_path, mmap_mode="r")
    present = presence(arr, max(1, round(MIN_PRESENT_RUN * fps)))

    lines, trimmed, dropped = [], 0, 0
    for line in txt_path.read_text(encoding="utf-8-sig").splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        s, e = int(m[1]) + FRAME_OFFSET, int(m[2]) + FRAME_OFFSET
        idx = np.flatnonzero(present[s:e + 1])
        if idx.size == 0:              # 整句都沒有人
            dropped += 1
            continue
        ns, ne = s + int(idx[0]), s + int(idx[-1])
        trimmed += (ns, ne) != (s, e)
        lines.append(f"{ns - FRAME_OFFSET}-{ne - FRAME_OFFSET}: {m[3]}\n")

    if trimmed or dropped:
        txt_path.write_text("".join(lines), encoding="utf-8")
    return trimmed, dropped


def run_part(part):
    if is_stt_part(part):
        print(f"[跳過] part {part}: 是 STT 路徑的 part")
        return
    pause_dir = Path(PAUSE_DIR) / part
    if not pause_dir.is_dir():
        print(f"[跳過] part {part}: {pause_dir} 不存在，請先跑 02find_sign_pauses.py")
        return
    fps_table = load_fps_table(Path(FPS_CSV) / f"fps_{part}.csv")

    files = sorted(pause_dir.glob(f"*/*{TXT_SUFFIX}.txt"))
    n_files = n_trim = n_drop = 0
    failed = []
    for txt in tqdm(files, desc=f"part {part}", unit="file"):
        name = f"{txt.parent.name}/{txt.name.removesuffix(f'{TXT_SUFFIX}.txt')}"
        try:
            t, d = trim_file(Path(NPY_DIR) / part / f"{name}.npy", txt, fps_table[name])
        except Exception as exc:
            failed.append((name, f"{type(exc).__name__}: {exc}"))
            continue
        n_files += bool(t or d)
        n_trim += t
        n_drop += d
        if d:
            tqdm.write(f"  {name}: 刪掉 {d} 句 (整句沒有人)")

    print(f"part {part}: {len(files)} 個檔案，{n_files} 個有變動；裁掉頭尾 {n_trim} 句、刪掉 {n_drop} 句")
    for name, error in failed:
        print(f"  失敗 {name}：{error}")


def main():
    answer = input("part (例如 3、3,6,8 或 all): ").strip()
    if answer.lower() == "all":
        parts = sorted((p.name for p in Path(PAUSE_DIR).iterdir() if p.is_dir()),
                       key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))
        parts = [p for p in parts if not is_stt_part(p)]
    else:
        parts = [p for p in re.split(r"[,\s，]+", answer) if p]
    if not parts:
        print("沒有輸入 part")
        return
    print(f"要處理的 part：{'、'.join(parts)}")
    for part in parts:
        run_part(part)


if __name__ == "__main__":
    main()
