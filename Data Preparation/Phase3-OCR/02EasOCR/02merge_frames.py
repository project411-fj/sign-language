import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from tqdm import tqdm

INPUT_DIR = Path(r"Data Preparation\Phase3-OCR\OCR_output\01EasOCR_text")      # 01EasOCR_text/<part>/<n>/<start>_<end>_frames.txt
OUTPUT_DIR = Path(r"Data Preparation\Phase3-OCR\OCR_output\02EasOCR_merged")    # 02EasOCR_merged/<part>/<n>/<start>_<end>_frames.txt
THRESHOLD = 0.8                # 相似度門檻
MAX_GAP = float("inf")                    # frame 編號差距 <= 此值才算相鄰


def similarity(a, b):
    return SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()


def read_frames(path):
    frames = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(\d+):\s*(.+)", line)
        if m:
            bucket = frames.setdefault(int(m.group(1)), [])
            if m.group(2) not in bucket:
                bucket.append(m.group(2))
    return {k: " ".join(frames[k]) for k in sorted(frames)}


def merge_segments(frames):
    segments = []
    for frame, text in frames.items():
        if segments:
            seg = segments[-1]
            rep = seg["counter"].most_common(1)[0][0]
            if frame - seg["end"] <= MAX_GAP and max(similarity(text, seg["last"]), similarity(text, rep)) >= THRESHOLD:
                seg["end"], seg["last"] = frame, text
                seg["counter"][text] += 1
                continue
        segments.append({"start": frame, "end": frame, "last": text, "counter": Counter([text])})
    return [(s["start"], s["end"], s["counter"].most_common(1)[0][0]) for s in segments]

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


for num in parse_parts(input("part (可一次多個，例如 16,17,18、16-20 或 all): "), INPUT_DIR):
    srcs = sorted((INPUT_DIR / num).glob("*/*.txt"), key=lambda p: (int(p.parent.name), p.name))
    if not srcs:
        print(f"part {num}：{INPUT_DIR / num} 裡沒有檔案 (跳過)")
    for src in tqdm(srcs, desc=f"part {num}", unit="file"):
        segments = merge_segments(read_frames(src))
        out_dir = OUTPUT_DIR / num / src.parent.name   # 保留子目錄（1, 2, 3…），避免不同影片的片段檔名互相覆蓋
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / src.name).write_text(
            "".join(f"{s}-{e}: {t}\n" for s, e, t in segments), encoding="utf-8")