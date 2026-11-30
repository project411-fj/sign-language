"""把 subtitle_ocr.py 截下來的字幕圖送給 Gemini OCR，每個 <n> 存成一份「字幕文字庫」。

輸入：output/pick_frames/<part>/<n>/*.jpg   字幕截圖 (subtitle_ocr.py 的輸出；只用圖，不讀字幕 csv)
輸出：output_gemini/<part>/<n>.csv           這支影片 (<n>) 的字幕文字庫
      只有一欄 text，每列一行字幕，依截圖順序、去掉重複和空白；沒有時間 (文字庫不分時間)。
      Phase2 02gemini_correct.py 用它當文字庫修正同一個 <n> 的 STT 錯字。
      output_gemini/sheets/<part>/<n>.jpg：送給 Gemini 的拼接圖 (SAVE_SHEETS = True 時存，方便檢查)

送法：每個 <n> 的所有字幕截圖由上到下 (排成 COLUMNS 欄) 拼成「一張圖」，截圖之間用深灰色隔開；
一次請求送 N_PER_REQUEST 個 <n> (= N_PER_REQUEST 張圖)，Gemini 對每張圖回傳讀到的字幕行。
一次送太多、Gemini 失敗或漏讀太多行時，會自動把這次的圖切成兩半 (一張圖太大就把截圖分兩半重新拼圖) 重送。

執行後輸入 part：「13」、「13,14」或「all」。已經有輸出的 <n> 會跳過；中斷後重新執行會從還沒做完的繼續。
"""
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from google import genai
from google.genai import types

# ========== 設定 ==========
API_KEY = ""          # 在這裡貼上 Gemini API key；留空就讀環境變數 GEMINI_API_KEY
                      # 注意：填了 key 之後不要 commit / push 到 GitHub (公開的 key 會被盜用)

BASE = Path(__file__).resolve().parent
PICK_ROOT = BASE / "output" / "pick_frames"     # 字幕截圖
OUTPUT_ROOT = BASE / "output_gemini"            # 文字庫：output_gemini/<part>/<n>.csv
SAVE_SHEETS = True                              # True：把送出的拼接圖存到 output_gemini/sheets/ 方便檢查

MODEL_NAME = "gemini-3.5-flash-lite"
N_PER_REQUEST = 2      # 一次請求送幾個 <n> (一個 <n> = 一張拼接圖)
COLUMNS = 2            # 拼接圖排成幾欄 (截圖很多時圖會很長，排兩欄比較不會被 Gemini 縮得太小)
ROW_GAP = 8            # 截圖之間的深灰色間隔 (像素)
MEDIA_RESOLUTION = "MEDIA_RESOLUTION_HIGH"   # 圖片解析度 (字小時用 HIGH)；模型不支援時改成 None
MAX_RETRY = 3          # 單一請求失敗時最多重試幾次 (都失敗就切成兩半重送)
MAX_MISSING = 0.1      # 讀出的行數比截圖數少超過這個比例，就當作漏讀，切成兩半重送
MIN_SPLIT = 10         # 截圖少於這個數就不再切半 (失敗的 <n> 下次執行重做)
SLEEP_BETWEEN = 1.0    # 每次請求之間停幾秒

PROMPT = """你會收到幾張圖片，每張圖片是同一支電視新聞的字幕截圖由上到下拼成的 (可能排成好幾欄，先讀完左邊一欄再讀右邊一欄)，
截圖之間用深灰色的橫條隔開，每一條截圖是一則字幕。
請逐字讀出每張圖片裡所有字幕 (繁體中文，包含中文、英文、數字與標點)，當作這支影片的字幕文字庫。
規則：
- 每一條截圖讀成 lines 裡的一行，依截圖順序；截圖有兩行字時，由上到下接起來，中間空一格
- 照圖片上的字逐字讀，不要翻譯、不要改寫、不要補字、不要加任何說明
- 不要讀到上下相鄰的截圖；看不清楚或沒有字的截圖略過
回傳 JSON 陣列，每張圖片一個物件：{"image": 圖片編號, "lines": [字幕, 字幕, ...]}"""

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {"image": {"type": "INTEGER"}, "lines": {"type": "ARRAY", "items": {"type": "STRING"}}},
        "required": ["image", "lines"],
        "propertyOrdering": ["image", "lines"],
    },
}

client = genai.Client(api_key=API_KEY or None)   # API_KEY 留空 → 讀環境變數 GEMINI_API_KEY


# ---------------------------------------------------------------- 拼圖
def make_sheet(paths):
    """把截圖拼成一張圖 (排成 COLUMNS 欄、由上到下)，截圖之間用深灰色隔開。"""
    crops = [cv2.imread(str(p)) for p in paths]
    cell_w = max(c.shape[1] for c in crops)
    per_col = -(-len(crops) // COLUMNS)                  # 每欄幾張 (無條件進位)
    columns = []
    for c0 in range(0, len(crops), per_col):
        rows = []
        for crop in crops[c0:c0 + per_col]:
            h, w = crop.shape[:2]
            row = np.full((h + ROW_GAP, cell_w, 3), 60, np.uint8)     # 深灰底，截圖之間有間隔
            row[:h, :w] = crop
            rows.append(row)
        columns.append(np.vstack(rows))
    height = max(c.shape[0] for c in columns)
    columns = [np.vstack([c, np.full((height - c.shape[0], cell_w, 3), 60, np.uint8)]) for c in columns]
    gap = np.full((height, 20, 3), 255, np.uint8)        # 欄與欄之間的白色分隔
    out = columns[0]
    for c in columns[1:]:
        out = np.hstack([out, gap, c])
    return out


# ---------------------------------------------------------------- Gemini
def ask_gemini(groups):
    """groups = [(n, [截圖路徑, ...]), ...] → ([每張圖讀出的行], usage, [拼接圖, ...])。"""
    contents, sheets = [PROMPT], []
    for i, (n, paths) in enumerate(groups, start=1):
        sheet = make_sheet(paths)
        sheets.append(sheet)
        contents.append(f"【圖片 {i}：<n> {n}，{len(paths)} 條截圖】")
        contents.append(types.Part.from_bytes(data=cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(),
                                              mime_type="image/jpeg"))
    config = dict(response_mime_type="application/json", response_schema=RESPONSE_SCHEMA, temperature=0)
    if MEDIA_RESOLUTION:
        config["media_resolution"] = MEDIA_RESOLUTION
    response = client.models.generate_content(model=MODEL_NAME, contents=contents,
                                              config=types.GenerateContentConfig(**config))
    found = {int(item["image"]): [" ".join(t.split()) for t in item["lines"]] for item in json.loads(response.text)}
    return [found.get(i) for i in range(1, len(groups) + 1)], response.usage_metadata, sheets


def recognize(groups, stats, label):
    """回傳跟 groups 一一對應的 list：讀出的行 (list) 或 None (失敗)。
    失敗或漏讀太多時切成兩半重送：好幾個 <n> 就分成兩組；只剩一個 <n> 就把它的截圖分兩半重新拼圖。"""
    results = None
    for attempt in range(1, MAX_RETRY + 1):
        try:
            results, usage, _ = ask_gemini(groups)
            stats["requests"] += 1
            stats["in"] += usage.prompt_token_count or 0
            stats["out"] += usage.candidates_token_count or 0
            short = [n for (n, paths), lines in zip(groups, results)
                     if lines is None or len(lines) < (1 - MAX_MISSING) * len(paths)]
            if short and (len(groups) > 1 or len(groups[0][1]) >= MIN_SPLIT):
                print(f"\n  {label}：<n> {'、'.join(short)} 漏讀太多行，切成兩半重送")
                results = None
            break
        except Exception as e:
            print(f"\n  {label}：第 {attempt} 次失敗：{e}")
            time.sleep(2 ** attempt)
    time.sleep(SLEEP_BETWEEN)
    if results is not None:
        return [lines if lines is not None else [] for lines in results]
    if len(groups) > 1:
        half = len(groups) // 2
        return recognize(groups[:half], stats, label) + recognize(groups[half:], stats, label)
    n, paths = groups[0]
    if len(paths) < MIN_SPLIT:
        return [None]
    half = len(paths) // 2
    a, b = recognize([(n, paths[:half])], stats, label)[0], recognize([(n, paths[half:])], stats, label)[0]
    return [None if a is None or b is None else a + b]


# ---------------------------------------------------------------- 檔案
def write_lexicon(path, lines):
    """去掉空白、NOWORD 和重複的行 (保留第一次出現的順序)，寫成只有 text 一欄的 csv。"""
    seen, rows = set(), []
    for t in lines:
        if t and t != "NOWORD" and t not in seen:
            seen.add(t)
            rows.append(t)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.csv")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text"])
        writer.writerows([t] for t in rows)
    temp.replace(path)
    return len(rows)


def parse_parts(answer, root):
    answer = answer.strip()
    if answer.lower() == "all":
        return sorted((p.name for p in root.iterdir() if p.is_dir()), key=lambda x: (len(x), x))
    return [p.strip() for p in answer.split(",") if p.strip()]


def pick_key(p):
    """<start>_<end>_sXX.jpg → 依片段時間、字幕順序排序。"""
    return [int(x.lstrip("s")) for x in p.stem.split("_") if x.lstrip("s").isdigit()]


def run_part(part, stats):
    ns = sorted((d.name for d in (PICK_ROOT / part).iterdir() if d.is_dir() and d.name.isdigit()), key=int)
    todo = {}                                          # <n> → 截圖 (依順序)
    for n in ns:
        if (OUTPUT_ROOT / part / f"{n}.csv").exists():
            continue
        paths = sorted((PICK_ROOT / part / n).glob("*.jpg"), key=pick_key)
        if paths:
            todo[n] = paths
    print(f"\n===== part {part}：共 {len(ns)} 個 <n>，{len(ns) - len(todo)} 個已經做過或沒有截圖 (跳過)，"
          f"這次處理 {len(todo)} 個 (每次送 {N_PER_REQUEST} 個) =====")

    order = sorted(todo, key=int)
    for k in range(0, len(order), N_PER_REQUEST):
        chunk = order[k:k + N_PER_REQUEST]
        label = f"part {part} <n> {'、'.join(chunk)}"
        groups = [(n, todo[n]) for n in chunk]
        print(f"[{min(k + N_PER_REQUEST, len(order))}/{len(order)}] {label}：{sum(len(p) for _, p in groups)} 張截圖",
              flush=True)
        if SAVE_SHEETS:                                # 存整個 <n> 的拼接圖 (切半重送時送的是分開的圖)
            for n, paths in groups:
                path = OUTPUT_ROOT / "sheets" / part / f"{n}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), make_sheet(paths), [cv2.IMWRITE_JPEG_QUALITY, 90])
        for (n, paths), lines in zip(groups, recognize(groups, stats, label)):
            stats["images"] += len(paths)
            if lines is None:
                stats["failed"].append(f"{part}/{n}")  # 失敗：不寫出，下次重做
                continue
            count = write_lexicon(OUTPUT_ROOT / part / f"{n}.csv", lines)
            stats["lines"] += count
            print(f"  <n> {n}：{len(paths)} 張截圖 → 文字庫 {count} 行")


def main():
    parts = parse_parts(input("part (例如 13、13,14 或 all): "), PICK_ROOT)
    if not parts:
        print("沒有輸入 part")
        return
    stats = {"requests": 0, "images": 0, "lines": 0, "in": 0, "out": 0, "failed": []}
    for part in parts:
        if not (PICK_ROOT / part).is_dir():
            print(f"part {part}：找不到 {PICK_ROOT / part}，請先跑 subtitle_ocr.py，跳過")
            continue
        run_part(part, stats)

    print("\n--- 結果 ---")
    print(f"送出 {stats['images']} 張截圖 (請求 {stats['requests']} 次)，文字庫共 {stats['lines']} 行")
    print(f"輸入 Token: {stats['in']}，輸出 Token: {stats['out']}，總消耗 Token: {stats['in'] + stats['out']}")
    if stats["failed"]:
        print(f"\n有 {len(stats['failed'])} 個 <n> 沒有成功 (沒有寫出)，重新執行程式即可只重跑這些：")
        for name in stats["failed"]:
            print(f"  {name}")


if __name__ == "__main__":
    main()
