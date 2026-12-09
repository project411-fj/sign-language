import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import easyocr
import numpy as np
import torch
import torch.nn.functional as F
from easyocr import recognition
from easyocr.utils import reformat_input_batched
from tqdm import tqdm

# ========== 設定 ==========
INPUT_DIR = Path("Data Preparation") / "Phase3-OCR" / "01frames_crop"                    # frames_crop/<part>/<n>/<start>_<end>_frames/*.jpg
                                                                                        # 或 <start>_<end>_frames.mp4 (crop_subtitle.py 的輸出，第 k 格 = frame_00000k.jpg)
OUTPUT_DIR = Path("Data Preparation") / "Phase3-OCR" / "OCR_output" / "01EasOCR_text"  # 01EasOCR_text/<part>/<n>/<start>_<end>_frames.txt
STEP = 15            # 粗掃取樣間隔（幀）
CHUNK = 16           # 一次送進文字偵測的幀數上限（最小 1）
CHUNK_PIXELS = 2_000_000   # 一次送進文字偵測的總像素上限：畫面大的片段自動少送幾格 (顯存不足就調小)
                     # 文字偵測吃的顯存和「格數 × 每格像素」成正比。實測 (RTX 5060 Ti 8 GB)：
                     # 1106x88 (part 13) 一次 16 格沒問題；2804x164 (part 21) 一次 16 格要 7 GB，超過顯卡會溢到
                     # 一般記憶體，只剩 3.4 格/秒；一次 4 格 (約 1.8M 像素) 只要 2.2 GB，15.7 格/秒
BATCH_SIZE = 64     # 文字辨識階段的 batch size（顯存不足就調小）
IO_THREADS = 8       # 讀圖的執行緒數
FINE_SEARCH = "binary"   # 細掃 (只處理前後兩個取樣點文字不同的區間) 怎麼找換句的那一格：
                         # "binary" 二分搜尋，每個區間約 log2(STEP) 格；"linear" 把區間裡每一格都 OCR (原本的做法)
REUSE_SAME_IMAGE = True  # 畫面和已經 OCR 過的格一樣 (字幕沒換) 就沿用那格的文字，不再 OCR：
                     # 粗掃時和上一個 OCR 過的取樣點比，細掃 (二分搜尋) 時和左右兩端比。
                     # 實測 part 21 (8 個片段)：真的換句時，縮圖上變化大的像素最少約 2900 個；同一句字幕
                     # 大多是 0 (99% 在 160 以內)。同一句被 OCR 成不同字 (萬元/萬完) 的跳動也會跟著消失。
                     # 要每個取樣點都 OCR (以前的做法) 就改成 False
DIFF_LEVEL = 40      # 縮圖 (灰階、1/4) 上亮度差超過這個值的像素才算「有變」
DIFF_PIXELS = 0.03   # 「有變」的像素 <= 縮圖高度² × 這個值，就當成同一個畫面
                     # (part 21 縮圖高 41 → 50 個像素；換掉一個字大約會變 150 個以上)
HALF = True          # 模型用半精度 (float16) 算：實測 (6 個 part 1374 格) 約快 1.4 倍、顯存更少，
                     # 1368 格文字和 float32 完全相同，其餘是片尾字卡雜字或兩行合併成一行的小差異
                     # (後面送 API 會再修正)；要和以前的輸出完全一致就改成 False
THREADS = 3          # PyTorch / OpenCV 在 CPU 上用幾個執行緒 (None = 預設，用全部核心)
                     # 實測 (14 核、RTX 5060 Ti)：1、2 約 4.5 格/秒；3 以上都約 14 格/秒，3 吃最少 CPU (約 2.4 核)
                     # 預設會開跟核心數一樣多的執行緒，但每一格的 CPU 工作很小，執行緒多了大多在互相等待：
                     # CPU 會吃到 90% 以上，速度卻沒有變快。可以試 2、4、8，選副進度條每秒格數最高的

if THREADS:
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(THREADS)

reader = easyocr.Reader(["ch_tra"], gpu=True)

_original_recognizer_predict = recognition.recognizer_predict


def _gpu_recognizer_predict(model, converter, test_loader, batch_max_length, ignore_idx, char_group_idx,
                            decoder="greedy", beamWidth=5, device="cpu"):
    """= easyocr.recognition.recognizer_predict (greedy)，但全部在 GPU 上算。
    原本把「每個位置 × 幾千個中文字」的機率表搬回 CPU 用 numpy 處理、再搬回 GPU、再搬回 CPU，
    佔了大部分時間；這裡在 GPU 上做完同樣的計算 (softmax → 忽略字設 0 → 重新正規化 → 取最大)，
    只把每個位置的最大值和字的編號搬回來。"""
    if decoder != "greedy":
        return _original_recognizer_predict(model, converter, test_loader, batch_max_length, ignore_idx,
                                            char_group_idx, decoder, beamWidth, device)
    model.eval()
    ignore = None
    result = []
    with torch.no_grad():
        for image_tensors in test_loader:
            batch_size = image_tensors.size(0)
            image = image_tensors.to(device)
            text_for_pred = torch.zeros(batch_size, batch_max_length + 1, dtype=torch.long, device=device)
            preds = model(image, text_for_pred).float()
            if ignore is None:
                ignore = torch.zeros(preds.size(2), dtype=torch.bool, device=device)
                ignore[list(ignore_idx)] = True
            # 「softmax → 忽略的字設 0 → 重新正規化」= 只在沒忽略的字裡做 softmax
            values, indices = F.softmax(preds.masked_fill(ignore, float("-inf")), dim=2).max(2)
            values, indices = values.cpu().numpy(), indices.cpu().numpy()
            preds_size = torch.IntTensor([preds.size(1)] * batch_size)
            preds_str = converter.decode_greedy(indices.reshape(-1), preds_size.data)
            for text, v, i in zip(preds_str, values, indices):
                max_probs = v[i != 0]
                result.append([text, recognition.custom_mean(max_probs if len(max_probs) else np.array([0]))])
    return result


recognition.recognizer_predict = _gpu_recognizer_predict   # get_text 會呼叫這個

if HALF:
    # 模型在 autocast 裡用半精度算，輸出轉回 float32 (EasyOCR 後面的 OpenCV 處理不吃 float16)
    def _to_float32(module, inputs, output):
        return tuple(o.float() for o in output) if isinstance(output, tuple) else output.float()
    reader.detector.register_forward_hook(_to_float32)
    reader.recognizer.register_forward_hook(_to_float32)


def frame_no(path):
    return int(path.stem.split("_")[-1])


class JpgFrames:
    """crop_text.py 的輸出：一格一張 jpg"""
    def __init__(self, frame_dir, pool):
        self.paths = sorted(frame_dir.glob("*.jpg"), key=frame_no)
        self.numbers = [frame_no(p) for p in self.paths]
        self.pool = pool
        h, w = cv2.imread(str(self.paths[0])).shape[:2]
        self.size = (w, h)

    def load(self, idx):
        return list(self.pool.map(lambda i: cv2.imread(str(self.paths[i])), idx))

    def close(self):
        pass


class VideoFrames:
    """crop_subtitle.py 的輸出：一個片段一支 mp4，第 k 格 (從 1 開始) 就是 frame_00000k.jpg。
    依序往後讀 (粗掃、細掃要的格都是由小到大)，要回頭才重新開檔。"""
    def __init__(self, path):
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                              "-show_entries", "stream=width,height,nb_read_packets", "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, check=True).stdout.strip()
        w, h, n = (int(x) for x in out.split(",")[:3])
        self.path, self.numbers, self.size = path, list(range(1, n + 1)), (w, h)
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


def read_batch(images):
    """= reader.readtext_batched(images)，但辨識改成整批一起做 → 每張的文字 list。
    readtext_batched 偵測是整批做，辨識卻是一張一張呼叫 (每張只有 1~3 個框，GPU 幾乎都在等)。
    這裡把整批灰階圖上下疊成一張高圖、框的 y 加上位移，一次辨識全部的框，再依框的中心分回各張。
    框先夾在自己那張的範圍內 (和 EasyOCR 切框時的處理相同)，不會切到隔壁張。
    實測 6 個 part 1374 格：1372 格文字完全相同 (2 格是片尾字卡上的雜字)，整體約快 1.3 倍。"""
    with torch.autocast("cuda", dtype=torch.float16, enabled=HALF):
        return _read_batch(images)


def _read_batch(images):
    img, grey = reformat_input_batched(images)
    horizontal, free = reader.detect(img, reformat=False)
    h = grey.shape[1]
    tall = grey.reshape(-1, grey.shape[2])
    boxes = [[x1, x2, max(y1, 0) + k * h, min(y2, h) + k * h]
             for k, frame_boxes in enumerate(horizontal) for x1, x2, y1, y2 in frame_boxes]
    out = [[] for _ in images]
    if boxes:
        for box, text, _ in reader.recognize(tall, boxes, [], batch_size=BATCH_SIZE, reformat=False):
            out[int(sum(p[1] for p in box) / 4) // h].append(text)
    for k, frame_free in enumerate(free):          # 斜的框 (字幕很少有) 照原本方式逐張辨識
        if frame_free:
            out[k] += [text for _, text, _ in reader.recognize(grey[k], [], frame_free, batch_size=BATCH_SIZE, reformat=False)]
    return out


def ocr(frames, idx, bar, phase):
    """OCR frames 中第 idx 幾張，回傳每張的文字 tuple，並更新副進度條。"""
    bar.reset(total=len(idx))
    bar.set_description(f"  {phase}")
    out = []
    w, h = frames.size                             # 同一個片段每格大小都一樣
    chunk = max(1, min(CHUNK, CHUNK_PIXELS // (w * h)))
    for c in range(0, len(idx), chunk):
        images = frames.load(idx[c:c + chunk])
        for texts in read_batch(images):
            out.append(tuple(t.strip() for t in texts if t.strip()))
        bar.update(len(images))
    return out


def thumb(image):
    """比對用的縮圖：灰階、長寬縮成 1/4"""
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (max(1, g.shape[1] // 4), max(1, g.shape[0] // 4)), interpolation=cv2.INTER_AREA)


def same_image(a, b):
    """兩張縮圖是不是同一個畫面：變化超過 DIFF_LEVEL 的像素數 <= 門檻。門檻跟著字的大小 (縮圖高度的平方) 變。"""
    return np.count_nonzero(cv2.absdiff(a, b) > DIFF_LEVEL) <= DIFF_PIXELS * a.shape[0] ** 2


def look(frames, idx, bar, phase, thumbs, reuse):
    """依序讀 idx 這些格 (由小到大)、存縮圖到 thumbs；reuse(i) 回傳一格可以沿用文字的格 (畫面一樣)，
    回傳 None 才 OCR。→ ({格: OCR 文字}, {格: 沿用哪一格})"""
    bar.reset(total=len(idx))
    bar.set_description(f"  {phase}")
    w, h = frames.size                             # 同一個片段每格大小都一樣
    chunk = max(1, min(CHUNK, CHUNK_PIXELS // (w * h)))
    texts, alias, todo = {}, {}, []

    def run():
        if not todo:
            return
        for (i, _), found in zip(todo, read_batch([image for _, image in todo])):
            texts[i] = tuple(t.strip() for t in found if t.strip())
        todo.clear()

    for c in range(0, len(idx), chunk):
        part = idx[c:c + chunk]
        for i, image in zip(part, frames.load(part)):
            if REUSE_SAME_IMAGE:
                thumbs[i] = thumb(image)
            ref = reuse(i) if REUSE_SAME_IMAGE else None
            if ref is None:
                todo.append((i, image))
            else:
                alias[i] = ref
        if len(todo) >= chunk:
            run()
        bar.update(len(part))
    run()
    return texts, alias


def process_video(frame_src, out_path, pool, bar):
    frames = VideoFrames(frame_src) if frame_src.suffix == ".mp4" else JpgFrames(frame_src, pool)
    try:
        return scan(frames, out_path, bar)
    finally:
        frames.close()


def scan(frames, out_path, bar):
    paths = frames.numbers                                  # 每一格的編號 (frame_000123.jpg -> 123)
    labels = [None] * len(paths)
    thumbs = {}                                             # 讀過的格的縮圖 (REUSE_SAME_IMAGE 比對用)

    # 1. 粗掃：每 STEP 幀取樣一次（最後一幀一定取）；畫面和上一個 OCR 過的取樣點一樣就沿用它的文字
    samples = list(range(0, len(paths), STEP))
    if samples[-1] != len(paths) - 1:
        samples.append(len(paths) - 1)
    anchor = [None]                                         # 上一個 OCR 過的取樣點

    def same_as_anchor(i):
        if anchor[0] is not None and same_image(thumbs[i], thumbs[anchor[0]]):
            return anchor[0]
        anchor[0] = i
        return None

    texts, alias = look(frames, samples, bar, "粗掃", thumbs, same_as_anchor)
    for i in samples:
        labels[i] = texts[i] if i in texts else labels[alias[i]]
    measured = len(texts)

    # 2. 細掃：前後兩個取樣點文字不同 → 找出真實邊界
    pairs = [(a, b) for a, b in zip(samples, samples[1:]) if labels[a] != labels[b]]
    if FINE_SEARCH == "binary":
        # 二分搜尋：讀中間那格，和左邊一樣就往右找、和右邊一樣就往左找，直到左右相鄰。
        # 所有區間同一輪的中間格一起 OCR (一輪一批)，大約 log2(STEP) 輪。畫面和左端或右端一樣就不用 OCR。
        # 中間那格和兩邊都不一樣 (區間裡換了兩次字幕，或 OCR 雜訊)：這個區間剩下的部分改成逐格讀。
        active, linear = [list(p) for p in pairs], []
        while active:
            mids = [(lo + hi) // 2 for lo, hi in active]
            ends = {m: (lo, hi) for (lo, hi), m in zip(active, mids)}

            def same_as_end(m):
                lo, hi = ends[m]
                return lo if same_image(thumbs[m], thumbs[lo]) else hi if same_image(thumbs[m], thumbs[hi]) else None

            texts, alias = look(frames, mids, bar, "細掃", thumbs, same_as_end)
            measured += len(texts)
            nxt = []
            for (lo, hi), m in zip(active, mids):
                labels[m] = t = texts[m] if m in texts else labels[alias[m]]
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