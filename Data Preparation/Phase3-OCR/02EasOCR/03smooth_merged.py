import re
from difflib import SequenceMatcher
from pathlib import Path
from tqdm import tqdm

MERGED_DIR = Path(r"Data Preparation\Phase3-OCR\OCR_output\02EasOCR_merged")   # merge_frames.py 的輸出（直接覆蓋）
THRESHOLD = 0.8                # 相似度門檻
MIN_FRAMES = 10                # 短於此幀數的區間視為 OCR 雜訊，直接丟掉


def similarity(a, b):
    return SequenceMatcher(None, a.replace(" ", ""), b.replace(" ", "")).ratio()


def smooth(segments):
    out = []
    for s, e, t in segments:
        if e - s + 1 < MIN_FRAMES:
            continue
        if out and similarity(t, out[-1][2]) >= THRESHOLD:
            ps, pe, pt = out[-1]
            out[-1] = (ps, e, pt if pe - ps >= e - s else t)   # 文字取較長區間的版本
        else:
            out.append((s, e, t))
    return out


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


for num in parse_parts(input("part (可一次多個，例如 16,17,18、16-20 或 all): "), MERGED_DIR):
    for path in tqdm(sorted((MERGED_DIR / num).glob("*/*.txt")), desc=f"part {num}", unit="file"):
        segments = [(int(s), int(e), t) for s, e, t in
                    re.findall(r"(\d+)-(\d+):\s*(.+)", path.read_text(encoding="utf-8"))]
        path.write_text("".join(f"{s}-{e}: {t}\n" for s, e, t in smooth(segments)), encoding="utf-8")