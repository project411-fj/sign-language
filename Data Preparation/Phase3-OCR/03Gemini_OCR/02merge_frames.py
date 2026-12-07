import re
from pathlib import Path

from tqdm import tqdm

# ========== 設定 ==========
BASE = Path("Data Preparation/Phase3-OCR/OCR_output")
INPUT_DIR = BASE / "04GeminiOCR_context"
OUTPUT_DIR = BASE / "05GeminiOCR_merged"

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
    files = sorted((INPUT_DIR / num).glob("*/*_frames.txt"), key=lambda p: (int(p.parent.name), p.name))

    before = after = 0
    for src in tqdm(files, desc=f"part {num}", unit="file"):
        segments = []   # [起始幀, 結束幀, 文字]
        for s, e, t in re.findall(r"(\d+)-(\d+):[ \t]*(.*)", src.read_text(encoding="utf-8")):
            if segments and t.replace(" ", "") == segments[-1][2].replace(" ", ""):
                segments[-1][1] = int(e)            # 和上一個文字相同 → 延長上一個區間
            else:
                segments.append([int(s), int(e), t])
            before += 1
        after += len(segments)

        out = OUTPUT_DIR / num / src.parent.name / src.name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(f"{s}-{e}: {t}\n" for s, e, t in segments), encoding="utf-8")

    print(f"part {num}：{len(files)} 個檔案，區間 {before} → {after}（合併掉 {before - after} 個）")
