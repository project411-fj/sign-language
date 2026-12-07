import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import easyocr
import torch
from tqdm import tqdm

# ========== 設定 ==========
INPUT_DIR = Path("Data Preparation") / "Phase3-OCR" / "01frames_crop"                    # frames_crop/<part>/<n>/<start>_<end>_frames/*.jpg
                                                                                        # 或 <start>_<end>_frames.mp4 (crop_subtitle.py 的輸出，第 k 格 = frame_00000k.jpg)
OUTPUT_DIR = Path("Data Preparation") / "Phase3-OCR" / "OCR_output" / "01EasOCR_text"  # 01EasOCR_text/<part>/<n>/<start>_<end>_frames.txt
STEP = 15            # 粗掃取樣間隔（幀）
CHUNK = 16           # 一次送進文字偵測的幀數（記憶體不足就調小，最小 1）
BATCH_SIZE = 128     # 文字辨識階段的 batch size（顯存不足就調小）
IO_THREADS = 8       # 讀圖的執行緒數
FINE_SEARCH = "binary"   # 細掃 (只處理前後兩個取樣點文字不同的區間) 怎麼找換句的那一格：
                         # "binary" 二分搜尋，每個區間約 log2(STEP) 格；"linear" 把區間裡每一格都 OCR (原本的做法)
THREADS = 3          # PyTorch / OpenCV 在 CPU 上用幾個執行緒 (None = 預設，用全部核心)
                     # 實測 (14 核、RTX 5060 Ti)：1、2 約 4.5 格/秒；3 以上都約 14 格/秒，3 吃最少 CPU (約 2.4 核)
                     # 預設會開跟核心數一樣多的執行緒，但每一格的 CPU 工作很小，執行緒多了大多在互相等待：
                     # CPU 會吃到 90% 以上，速度卻沒有變快。可以試 2、4、8，選副進度條每秒格數最高的

if THREADS:
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(THREADS)

reader = easyocr.Reader(["ch_tra"], gpu=True)


def frame_no(path):
    return int(path.stem.split("_")[-1])


class JpgFrames:
    """crop_text.py 的輸出：一格一張 jpg"""
    def __init__(self, frame_dir, pool):
        self.paths = sorted(frame_dir.glob("*.jpg"), key=frame_no)
        self.numbers = [frame_no(p) for p in self.paths]
        self.pool = pool

    def load(self, idx):
        return list(self.pool.map(lambda i: cv2.imread(str(self.paths[i])), idx))

    def close(self):
        pass


class VideoFrames:
    """crop_subtitle.py 的輸出：一個片段一支 mp4，第 k 格 (從 1 開始) 就是 frame_00000k.jpg。
    依序往後讀 (粗掃、細掃要的格都是由小到大)，要回頭才重新開檔。"""
    def __init__(self, path):
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                              "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, check=True).stdout.strip()
        self.path, self.numbers = path, list(range(1, int(out) + 1))
        self.cap, self.pos = None, 0

    def read(self, i):
        if self.cap is None or i < self.pos:
            if self.cap is not None:
                self.cap.release()
            self.cap, self.pos = cv2.VideoCapture(str(self.path)), 0
        while self.pos < i:
            self.cap.grab()
            self.pos += 1
        ok, image = self.cap.read()
        self.pos += 1
        if not ok:
            raise RuntimeError(f"{self.path} 讀不到第 {i + 1} 格")
        return image

    def load(self, idx):
        return [self.read(i) for i in idx]

    def close(self):
        if self.cap is not None:
            self.cap.release()


def ocr(frames, idx, bar, phase):
    """OCR frames 中第 idx 幾張，回傳每張的文字 tuple，並更新副進度條。"""
    bar.reset(total=len(idx))
    bar.set_description(f"  {phase}")
    out = []
    for c in range(0, len(idx), CHUNK):
        images = frames.load(idx[c:c + CHUNK])
        for res in reader.readtext_batched(images, batch_size=BATCH_SIZE):
            out.append(tuple(t.strip() for _, t, _ in res if t.strip()))
        bar.update(len(images))
    return out


def process_video(frame_src, out_path, pool, bar):
    frames = VideoFrames(frame_src) if frame_src.suffix == ".mp4" else JpgFrames(frame_src, pool)
    try:
        return scan(frames, out_path, bar)
    finally:
        frames.close()


def scan(frames, out_path, bar):
    paths = frames.numbers                                  # 每一格的編號 (frame_000123.jpg -> 123)
    labels = [None] * len(paths)

    # 1. 粗掃：每 STEP 幀 OCR 一次（最後一幀一定測）
    samples = list(range(0, len(paths), STEP))
    if samples[-1] != len(paths) - 1:
        samples.append(len(paths) - 1)
    for i, t in zip(samples, ocr(frames, samples, bar, "粗掃")):
        labels[i] = t

    # 2. 細掃：前後兩個取樣點文字不同 → 找出真實邊界
    pairs = [(a, b) for a, b in zip(samples, samples[1:]) if labels[a] != labels[b]]
    measured = len(samples)
    if FINE_SEARCH == "binary":
        # 二分搜尋：讀中間那格，和左邊一樣就往右找、和右邊一樣就往左找，直到左右相鄰。
        # 所有區間同一輪的中間格一起 OCR (一輪一批)，大約 log2(STEP) 輪。
        # 中間那格和兩邊都不一樣 (區間裡換了兩次字幕，或 OCR 雜訊)：這個區間剩下的部分改成逐格讀。
        active, linear = [list(p) for p in pairs], []
        while active:
            mids = [(lo + hi) // 2 for lo, hi in active]
            measured += len(mids)
            nxt = []
            for (lo, hi), m, t in zip(active, mids, ocr(frames, mids, bar, "細掃")):
                labels[m] = t
                if t == labels[lo]:
                    lo = m
                elif t == labels[hi]:
                    hi = m
                else:
                    linear.append((lo, hi))
                    continue
                if hi - lo > 1:
                    nxt.append([lo, hi])
            active = nxt
        gaps = sorted(i for lo, hi in linear for i in range(lo + 1, hi) if labels[i] is None)
    else:
        # 逐格：區間裡每一格都 OCR
        gaps = [i for a, b in pairs for i in range(a + 1, b)]
    for i, t in zip(gaps, ocr(frames, gaps, bar, "細掃")):
        labels[i] = t
    measured += len(gaps)

    # 3. 其餘沒測的幀：沿用前一格 (前後兩格文字相同，或二分搜尋確定邊界在更後面)
    for i in range(len(paths)):
        if labels[i] is None:
            labels[i] = labels[i - 1]

    temp = out_path.with_name(out_path.stem + ".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        for p, texts in zip(paths, labels):
            for text in texts:
                f.write(f"{p}: {text}\n")
    temp.replace(out_path)        # 寫完才改名：有 .txt 就表示這個片段做完了 (中斷時不會留下寫一半的 .txt)
    return measured, len(paths)


def parse_parts(text, root):
    """「16,17,18」、「16 17 18」、「16-20」或混用 (「13, 16-18」)；「all」= root 裡所有 part。照輸入順序、去掉重複。"""
    if text.strip().lower() == "all":
        return sorted((p.name for p in root.iterdir() if p.is_dir()), key=lambda x: (len(x), x))
    parts = []
    for item in text.replace("，", ",").replace(",", " ").split():
        if "-" in item:
            a, b = (int(x) for x in item.split("-", 1))
            parts += [str(i) for i in range(a, b + 1)]
        else:
            parts.append(item)
    return list(dict.fromkeys(parts))


if __name__ == "__main__":
    parts = parse_parts(input("part (可一次多個，例如 16,17,18、16-20 或 all): "), INPUT_DIR)
    todo = []          # (part, 片段)
    for num in parts:
        frame_dirs = sorted(
            [p for p in (INPUT_DIR / num).glob("*/*_frames") if p.is_dir()]
            + list((INPUT_DIR / num).glob("*/*_frames.mp4")),
            key=lambda p: (int(p.parent.name), p.name),
        )
        if not frame_dirs:
            print(f"part {num}：{INPUT_DIR / num} 裡沒有片段 (跳過)")
            continue
        # 已經有輸出 .txt 的片段跳過 (中斷後重新執行會從還沒做完的繼續；要重做就刪掉那個 .txt)
        done = [d for d in frame_dirs if (OUTPUT_DIR / num / d.parent.name / f"{d.stem}.txt").exists()]
        frame_dirs = [d for d in frame_dirs if d not in done]
        print(f"part {num}：{len(done)} 個片段已經做過 (跳過)，這次處理 {len(frame_dirs)} 個")
        todo += [(num, d) for d in frame_dirs]
    main_bar = tqdm(total=len(todo), desc=f"part {','.join(parts)}", unit="clip", position=0)
    sub_bar = tqdm(total=1, desc="  粗掃", unit="frame", position=1)
    total_ocr = total_frames = 0

    with ThreadPoolExecutor(IO_THREADS) as pool:
        for num, frame_dir in todo:
            main_bar.set_postfix_str(f"part {num} {frame_dir.parent.name}/{frame_dir.name}  已 OCR {total_ocr}/{total_frames} 幀")
            out_dir = OUTPUT_DIR / num / frame_dir.parent.name   # 保留子目錄（1, 2, 3…），避免不同影片的片段檔名互相覆蓋
            out_dir.mkdir(parents=True, exist_ok=True)
            c, n = process_video(frame_dir, out_dir / f"{frame_dir.stem}.txt", pool, sub_bar)
            total_ocr += c
            total_frames += n
            main_bar.update()
            # 每段做完把 PyTorch 留著的顯存還回去：不還的話會越積越多 (part 13 跑完一段就留 6~7 GB)，
            # 下一段需要更多時超過顯示卡的容量，Windows 會改用一般記憶體，速度慢十幾倍，看起來像卡住
            torch.cuda.empty_cache()

    main_bar.set_postfix_str(f"已 OCR {total_ocr}/{total_frames} 幀")
    sub_bar.close()
    main_bar.close()