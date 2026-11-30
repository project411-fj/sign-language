"""用 Gemini 修正語音轉文字 (01voice.py / Breeze) 的繁體中文錯字，而且只能用畫面字幕裡的字來改。

輸入：context_breeze/<part>/<n>/<start>_<end>.csv   (01voice.py 的輸出，欄位 start, end, text)
文字庫：OCR_ROOT/<part>/<n>.csv   (Phase3 STT_check/gemini_pick_ocr.py 讀出的整支影片字幕，一欄 text，沒有時間)
輸出：context_breeze_gemini/<part>/<n>/<start>_<end>.csv
      欄位 start, end, text, original：text 是修正後的句子，original 是原本的句子 (方便對照)；
      start、end 不變，句子數不變，所以 Phase5 STT/ 的程式可以直接讀 (把 STT_DIR 改成 context_breeze_gemini)。

把 output_gemini 當成文字庫：
    1. 每支影片 (<n>) 的 STT 句子跟「同一個 <n>」的文字庫 csv 一起送給 Gemini。
       Gemini 在任何一句發現錯字時，從這個 <n> 的整份文字庫裡找正確的字詞 (不限同一時間的字幕)，
       只回傳「哪一句、錯的字詞、正確的字詞」，不回傳整句 (整句回傳時 Gemini 會照字幕的斷句把字幕整行抄進來)。
    2. 程式自己把錯的字詞換掉，再檢查一次：錯的字詞要真的在那一句裡，而且
       a. 真正換掉的字 (去掉錯的字詞和正確的字詞前後相同的字)，連同正確的字詞裡前或後 CONTEXT 個字，
          原封不動出現在這個 <n> 的文字庫裡 → 採用 (例如「考量尚樺」→「考量善化」，文字庫裡要有「善化」)；
       b. 不然就逐段比對，每一段換上去的字連同句子裡前或後 CONTEXT 個字要出現在文字庫裡
          (例如「首次募集」→「首次邀集」，字幕裡要有「邀集」或「次邀」)，
          不符合的那一段還原成原本的字 (其他符合的地方照改)。只補字或只刪字的修改也還原。
    3. 沒有文字庫的 <n> 不送給 Gemini，句子原樣寫出。

一次請求送 N_PER_REQUEST 個 <n> (一支影片 = 一個 <n>，裡面所有片段的句子依時間順序排好一起送)，
Gemini 看得到整支影片的上下文。一次送太多或 Gemini 失敗時，會自動把這次的句子切成兩半重送。

執行後輸入 part：「13」、「13,14」或「all」(context_breeze 底下所有 part)。
已經修正過的檔案 (輸出檔已存在) 會跳過；中斷後重新執行，會從還沒做完的檔案繼續。
"""
import csv
import difflib
import json
import time
from pathlib import Path

from google import genai
from google.genai import types

# ========== 設定 ==========
API_KEY = ""          # 在這裡貼上 Gemini API key；留空就讀環境變數 GEMINI_API_KEY
                      # 注意：填了 key 之後不要 commit / push 到 GitHub (公開的 key 會被盜用)

INPUT_ROOT = Path("Data Preparation/Phase2-STT/context_breeze")            # 01voice.py 的輸出
OUTPUT_ROOT = Path("Data Preparation/Phase2-STT/context_breeze_gemini")    # 修正後的輸出
OCR_ROOT = Path("Data Preparation/Phase3-OCR/01frames_crop/STT_check/output_gemini")   # 文字庫 (gemini_pick_ocr.py 的輸出)

MODEL_NAME = "gemini-3.5-flash-lite"
N_PER_REQUEST = 2      # 一次請求送幾個 <n> (一個 <n> 大約 450 句、6,500 字)
MAX_RETRY = 3          # 單一請求失敗時最多重試幾次 (都失敗就切成兩半重送)
MIN_SPLIT = 20         # 句子少於這個數就不再切半 (失敗的檔案下次執行重做)
SLEEP_BETWEEN = 1.0    # 每次請求之間停幾秒
CONTEXT = 1           # 檢查換上去的字時，連同前後幾個字一起要在字幕裡找得到 (0 = 只看換上去的字)

TOPIC = ""   # 影片的主題，寫了可以幫 Gemini 判斷 (可以留空)

PROMPT = """你會收到語音辨識 (STT) 的逐句結果{topic}。
句子依片段分組，同一支影片的片段依時間順序排列，每句有編號，順序就是說話的順序。
每支影片都附了「字幕文字庫」：這支影片電視畫面上的全部字幕 (用 OCR 讀出來的)。

任務：找出 STT 句子裡同音或近音的錯字，並且「只能用同一支影片的字幕文字庫裡的字詞」來取代。
- 文字庫是整支影片的字幕，不用一句對一句、也不用管時間：這支影片任何一句 STT 的錯字，
  都可以到這支影片文字庫的任何一行裡找正確的字
- 錯字的正確寫法必須原封不動出現在同一支影片的字幕文字庫裡，才可以改；
  文字庫裡找不到正確寫法的錯字不要回報，不要憑自己的判斷改
- 只取代錯字：換上去的字數跟原本的字數一樣；不要改寫句子、不要換成同義詞、不要補字或刪字
- 字幕的斷句跟 STT 不一樣，不要把字幕整行搬過來，只回報錯的那幾個字
- 數字、英文保持原樣；不確定的地方不要回報

只回報要改的地方，每個錯字一個物件：
  index：STT 句子的編號
  wrong：這一句裡錯的字詞，從 STT 句子原封不動複製 (2~6 個字，可以連同前後的字，讓它在這一句裡只出現一次)
  correct：正確的字詞，從字幕文字庫原封不動複製，跟 wrong 一一對應 (例如 wrong「尚樺地區」→ correct「善化地區」)
同一句有好幾個錯字就回報好幾個物件；沒有錯字的句子不用回報；整批都沒有錯字就回傳空陣列 []。
回傳 JSON 陣列：[{{"index": 編號, "wrong": 錯的字詞, "correct": 正確的字詞}}, ...]"""

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {"index": {"type": "INTEGER"}, "wrong": {"type": "STRING"}, "correct": {"type": "STRING"}},
        "required": ["index", "wrong", "correct"],
        "propertyOrdering": ["index", "wrong", "correct"],
    },
}

client = genai.Client(api_key=API_KEY or None)   # API_KEY 留空 → 讀環境變數 GEMINI_API_KEY

SUBTITLES = {}   # 影片 (part/n) → [字幕, ...]
LEXICON = {}     # 影片 (part/n) → 這支影片所有字幕接起來 (去掉空白)，用來檢查換上去的字


# ---------------------------------------------------------------- Gemini
def ask_gemini(items):
    """items = [(影片 part/n, 片段名稱, 句子), ...] (依順序) → ({編號(從 1 開始): [(錯的字詞, 正確的字詞), ...]}, usage)。"""
    lines, video, current = [], None, None
    for i, (vid, clip, text) in enumerate(items, start=1):
        if vid != video:                          # 換影片：加這支影片的字幕文字庫 (整份都能找字)
            lines.append(f"===== 影片 {vid} =====")
            lines.append("字幕文字庫：")
            lines += [f"  {t}" for t in SUBTITLES[vid]]
            video = vid
        if clip != current:                       # 換片段：加標題
            lines.append(f"【片段 {clip}】STT 句子：")
            current = clip
        lines.append(f"{i}. {text}")             # 不附時間 (文字庫不分時間)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[PROMPT.format(topic=f"，內容是{TOPIC.strip()}" if TOPIC.strip() else ""), "\n".join(lines)],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0,
        ),
    )
    fixes = {}
    for item in json.loads(response.text):
        wrong, right = item["wrong"].strip(), item["correct"].strip()
        if wrong and right and wrong != right:
            fixes.setdefault(int(item["index"]), []).append((wrong, right))
    return fixes, response.usage_metadata


def correct(items, stats, label):
    """回傳跟 items 一一對應的 list：這句要改的 [(錯的字詞, 正確的字詞), ...] (沒有錯字是空 list) 或 False (請求失敗)。
    失敗時切成兩半各自重送。"""
    results = None
    for attempt in range(1, MAX_RETRY + 1):
        try:
            results, usage = ask_gemini(items)
            stats["requests"] += 1
            stats["in"] += usage.prompt_token_count or 0
            stats["out"] += usage.candidates_token_count or 0
            break
        except Exception as e:
            print(f"\n  {label}：{len(items)} 句，第 {attempt} 次失敗：{e}")
            time.sleep(2 ** attempt)
    time.sleep(SLEEP_BETWEEN)
    if results is not None:
        return [results.get(i, []) for i in range(1, len(items) + 1)]
    if len(items) < MIN_SPLIT:
        return [False] * len(items)
    half = len(items) // 2
    return correct(items[:half], stats, label) + correct(items[half:], stats, label)


def in_lexicon(new, j1, j2, lexicon):
    """new[j1:j2] 換上去的字，連同前一個或後一個字 (CONTEXT 個) 一起出現在文字庫裡才算數，
    避免單一個字剛好在字幕別處出現就被採用 (例如「焰」要以「焰火」或「日焰」出現)。"""
    part = new[j1:j2].replace(" ", "")
    if not part:
        return False
    left = new[max(0, j1 - CONTEXT):j1].replace(" ", "")
    right = new[j2:j2 + CONTEXT].replace(" ", "")
    if not left and not right:                    # 整句都換掉了：整段要在文字庫裡
        return part in lexicon
    return (left + part in lexicon if left else False) or (part + right in lexicon if right else False)


def fix_in_lexicon(wrong, right, lexicon):
    """Gemini 回報的「wrong → right」：去掉兩邊前後相同的字，剩下真正換掉的字 (core)；
    core 連同 right 裡前或後 CONTEXT 個字出現在文字庫裡，或 core 本身超過 CONTEXT 個字且在文字庫裡，才算數。
    例：「考量尚樺」→「考量善化」的 core 是「善化」；「卑南西」→「卑南溪」的 core 是「溪」，要找「南溪」。"""
    wrong, right = wrong.replace(" ", ""), right.replace(" ", "")
    p = 0
    while p < min(len(wrong), len(right)) and wrong[p] == right[p]:
        p += 1
    s = 0
    while s < min(len(wrong), len(right)) - p and wrong[-1 - s] == right[-1 - s]:
        s += 1
    core = right[p:len(right) - s]
    if not core:                                  # 只刪字：不算
        return False
    if len(core) > CONTEXT and core in lexicon:
        return True
    left, after = right[max(0, p - CONTEXT):p], right[len(right) - s:len(right) - s + CONTEXT]
    return bool(left and left + core in lexicon) or bool(after and core + after in lexicon)


def restrict(original, new, lexicon):
    """只留下「用文字庫裡的字取代」的修改，其他修改還原成原句的字。
    回傳 (結果句子, 採用的修改 [(原字, 新字)], 還原的修改 [(原字, 新字)])。"""
    out, kept, reverted = [], [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, original, new, autojunk=False).get_opcodes():
        old_part, new_part = original[i1:i2], new[j1:j2]
        if tag == "equal":
            out.append(old_part)
        elif tag == "replace" and in_lexicon(new, j1, j2, lexicon):
            out.append(new_part)                  # 取代，而且換上去的字在字幕裡：採用
            kept.append((old_part, new_part))
        else:
            out.append(old_part)                  # 字幕裡沒有、或只是補字 / 刪字：還原
            reverted.append((old_part, new_part))
    return "".join(out), kept, reverted


# ---------------------------------------------------------------- 檔案
def load_lexicon(part, n):
    """讀這支影片的文字庫 OCR_ROOT/<part>/<n>.csv (沒有就是空的)，存到 SUBTITLES / LEXICON。回傳行數。"""
    vid = f"{part}/{n}"
    path = OCR_ROOT / part / f"{n}.csv"
    subs = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            subs = [r["text"].strip() for r in csv.DictReader(f) if (r.get("text") or "").strip()]
    SUBTITLES[vid] = subs
    LEXICON[vid] = "\n".join(t.replace(" ", "") for t in subs)
    return len(subs)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{"start": r["start"], "end": r["end"], "text": (r.get("text") or "").strip()} for r in csv.DictReader(f)]


def write_rows(path, rows):
    """先寫暫存檔再改名，中斷不會留下只寫一半的檔案。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.csv")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "text", "original"])
        for r in rows:
            writer.writerow([r["start"], r["end"], r["text"], r["original"]])
    temp.replace(path)


def parse_parts(answer, root):
    """「3」→ ["3"]；「1,2,5」→ ["1", "2", "5"]；「all」→ root 底下所有 part (依數字排序)。"""
    answer = answer.strip()
    if answer.lower() == "all":
        return sorted((p.name for p in root.iterdir() if p.is_dir()), key=lambda x: (len(x), x))
    return [p.strip() for p in answer.split(",") if p.strip()]


def run_part(part, stats):
    in_dir, out_dir = INPUT_ROOT / part, OUTPUT_ROOT / part
    files = sorted((p for p in in_dir.glob("*/*.csv") if not p.stem.endswith(".tmp")),
                   key=lambda p: (int(p.parent.name), [int(x) for x in p.stem.split("_") if x.isdigit()]))
    todo = [p for p in files if not (out_dir / p.relative_to(in_dir)).exists()]
    groups = {}                                   # <n> → 還沒修正的檔案 (依時間順序)
    for p in todo:
        groups.setdefault(p.parent.name, []).append(p)
    ns = sorted(groups, key=int)
    print(f"\n===== part {part}：共 {len(files)} 個檔案，{len(files) - len(todo)} 個已經修正過 (跳過)，"
          f"這次處理 {len(todo)} 個 ({len(ns)} 個 <n>，每次送 {N_PER_REQUEST} 個) =====")

    for k in range(0, len(ns), N_PER_REQUEST):
        chunk = ns[k:k + N_PER_REQUEST]
        label = f"part {part} <n> {'、'.join(chunk)}"
        # 這次要送的句子 (依 <n>、片段、句子順序)；沒有文字庫的 <n> 不送
        tables, items, where = {}, [], []         # where[j] = (檔案, 第幾列, 影片 part/n)
        no_ocr = []
        for n in chunk:
            vid = f"{part}/{n}"
            has_ocr = load_lexicon(part, n) > 0
            if not has_ocr:
                no_ocr.append(n)
            for src in groups[n]:
                rows = read_rows(src)
                for r in rows:
                    r["original"] = r["text"]
                tables[src] = rows
                if not has_ocr:
                    continue
                for i, r in enumerate(rows):
                    if r["text"]:
                        items.append((vid, f"{vid}/{src.stem}", r["text"]))
                        where.append((src, i, vid))
        print(f"[{min(k + N_PER_REQUEST, len(ns))}/{len(ns)}] {label}：{len(tables)} 個檔案、送出 {len(items)} 句"
              + (f" (<n> {'、'.join(no_ocr)} 沒有文字庫，原樣寫出)" if no_ocr else ""), flush=True)
        stats["with_ocr"] += len(chunk) - len(no_ocr)
        stats["no_ocr"] += len(no_ocr)

        news = correct(items, stats, label) if items else []
        failed_files = set()
        for (src, i, vid), fixes in zip(where, news):
            rows = tables[src]
            name = f"{part}/{src.parent.name}/{src.name}"
            if fixes is False:
                failed_files.add(src)                 # 請求失敗：這個檔案不寫出，下次重做
                continue
            text = rows[i]["original"]
            for wrong, right in fixes:                # 程式自己換字，再檢查換上去的字在文字庫裡
                if wrong not in text:
                    stats["not_found"].append((name, text, wrong, right))
                    continue
                if fix_in_lexicon(wrong, right, LEXICON[vid]):
                    text = text.replace(wrong, right, 1)   # 換掉的字 (帶前後的字) 在文字庫裡：直接採用
                    stats["kept"] += 1
                    continue
                text, kept, reverted = restrict(text, text.replace(wrong, right, 1), LEXICON[vid])
                stats["kept"] += len(kept)
                stats["reverted"] += [(name, old, nw) for old, nw in reverted]
            rows[i]["text"] = text
            stats["changed"] += text != rows[i]["original"]
        stats["sentences"] += len(items)
        for src, rows in tables.items():
            if src in failed_files:
                stats["failed"].append(f"{part}/{src.parent.name}/{src.name}")
            else:
                write_rows(out_dir / src.relative_to(in_dir), rows)


def main():
    parts = parse_parts(input("part (例如 13、13,14 或 all): "), INPUT_ROOT)
    if not parts:
        print("沒有輸入 part")
        return
    if not OCR_ROOT.is_dir():
        print(f"找不到字幕文字庫 {OCR_ROOT}，請先跑 Phase3 STT_check/subtitle_ocr.py 和 gemini_pick_ocr.py")
        return
    stats = {"requests": 0, "with_ocr": 0, "no_ocr": 0, "in": 0, "out": 0, "sentences": 0,
             "changed": 0, "kept": 0, "reverted": [], "not_found": [], "failed": []}
    for part in parts:
        if not (INPUT_ROOT / part).is_dir():
            print(f"part {part}：找不到 {INPUT_ROOT / part}，跳過")
            continue
        run_part(part, stats)

    print("\n--- 結果 ---")
    print(f"{stats['with_ocr']} 個 <n> 有字幕文字庫；{stats['no_ocr']} 個 <n> 沒有 (句子原樣寫出)")
    print(f"送出 {stats['sentences']} 句 (請求 {stats['requests']} 次)，修改了 {stats['changed']} 句 "
          f"(採用 {stats['kept']} 處修改)")
    print(f"輸入 Token: {stats['in']}，輸出 Token: {stats['out']}，總消耗 Token: {stats['in'] + stats['out']}")
    if stats["reverted"]:
        print(f"\n有 {len(stats['reverted'])} 處修改用的字不在字幕文字庫裡，已還原：")
        for name, old, new in stats["reverted"][:20]:
            print(f"  {name}：「{old}」→「{new}」")
        if len(stats["reverted"]) > 20:
            print(f"  ...還有 {len(stats['reverted']) - 20} 處")
    if stats["not_found"]:
        print(f"\n有 {len(stats['not_found'])} 處 Gemini 回報的錯字在那一句裡找不到，沒有改：")
        for name, text, wrong, right in stats["not_found"][:20]:
            print(f"  {name}：{text}  (「{wrong}」→「{right}」)")
        if len(stats["not_found"]) > 20:
            print(f"  ...還有 {len(stats['not_found']) - 20} 處")
    if stats["failed"]:
        print(f"\n有 {len(stats['failed'])} 個檔案沒有全部修正成功 (沒有寫出)，重新執行程式即可只重跑這些：")
        for name in stats["failed"]:
            print(f"  {name}")


if __name__ == "__main__":
    main()
