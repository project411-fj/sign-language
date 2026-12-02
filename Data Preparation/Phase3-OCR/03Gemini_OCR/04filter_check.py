"""03merge_frames.py 之後執行：過濾 06GeminiOCR_merged 裡不是字幕的句子，並和 Gemini 字幕文字庫比對。
給 crop_subtitle.py 裁切的 part (13、14…) 用；part 1~12 是固定位置裁字幕，沒有這些問題。

1. 過濾 (直接改寫 06GeminiOCR_merged/<part>/<n>/<start>_<end>_frames.txt；改之前的檔案存到 06GeminiOCR_merged_raw/)
   標題      和這個片段的標題 (STT_check/output/<part>/<n>/<start>_<end>_title.csv 裡出現 >= TITLE_MIN_SEC 秒的) 相似 → 整句刪掉
             (_title.csv 裡較短的常常是被誤判成標題的字幕，不用)
   記者署名  「章明哲 台東報導」「游驗慈 郭俊麟 台北報導」「黃韻玲 編譯」 → 整句刪掉
   地點標籤  「雲林 北港」(兩個兩字的地名) → 整句刪掉
   日期      「日期 115年10月6日」→ 整句刪掉 (crop_subtitle.py 已經排除，這裡再保險一次)
   名條      「職稱 姓名」，例如「民進黨立委 王義川」「家長 謝小姐」「聲音來源 民宿業者 陳泳全」
             只有名條 → 整句刪掉；名條接在字幕前面 → 去掉開頭的名條，留下字幕 (時間不變)
             Gemini 把多行字幕用空格接成一行，所以從文字找「職稱 姓名」，符合下面其中一種就算：
             1. 職稱符合 ROLE_END (比較嚴的職稱字尾)；名字是「X先生/小姐…」時職稱不限
             2. 職稱符合 BROAD_END (放寬的字尾，例如「總統」「社工」「導演」)，而且字幕文字庫裡有一整列和它相似
                (文字庫是一行一列，名條在畫面上是獨立的一行；一般字幕「…令人驚豔的成長 快速成長」不會被誤判)
             3. Gemini 有時不留空格 (「遊客蔡先生就剛好來當地」)：看 crop_subtitle.py 的方框資料 (subtitle_boxes)，
                那段時間 EasyOCR 讀到的字幕開頭是名條 (有空格分開，例如「遊客 蔡先生 就剛好…」)，
                而且 Gemini 文字去掉空白後開頭和它相似 → 去掉那幾個字
                旁白「國防部長顧立雄透露」在方框資料裡是一整行沒有空格，不會被切
                (署名「章明哲台東報導」沒空格時和文字庫的署名列比)
             姓名的第一個字要是常見姓氏 (SURNAMES)，外國人名 (帶「(英語)」) 不看姓氏
   判斷錯的句子可以看 filter_log.txt。
   每次都從原檔 (06GeminiOCR_merged_raw) 重新過濾，再執行一次結果不變，filter_log.txt 也一樣完整，改過規則也會套用到全部；
   重新執行過 03merge_frames.py (06 變成新的內容) 時，會把新的內容當作原檔 (靠 06GeminiOCR_merged_raw/<part>/written.json 分辨)。

2. 比對 (和 STT_check/output_gemini/<part>/<n>.csv 的字幕文字庫，每列是畫面上的一行字幕)
   漏掉的字幕  文字庫有、06 裡找不到的行 (crop_subtitle.py 找框時沒找到)
   多出來的句子  06 有、文字庫裡找不到的句子 (可能是沒判斷出來的標題、名條或雜訊)
   「找不到」= 另一邊最像的那句也只有不到 FOUND 比例的字對得上。
   文字庫是把很多張截圖拼成一張給 Gemini 讀的，有些 <n> 讀得很差 (錯字多)，那些 <n> 的漏掉 / 多出會特別多，
   log 最前面有每個 <n> 的比例表，比例特別高的先看文字庫是不是讀錯。只列出來給人檢查，不會自動刪。

輸出：06GeminiOCR_merged/<part>/filter_log.txt   刪掉 / 改掉的句子、漏掉和多出來的字幕
執行後輸入 part：「13」、「13,14」。從 repo 根目錄執行。
"""
import csv
import hashlib
import json
import re
import shutil
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path

# ========== 設定 ==========
BASE = Path("Data Preparation/Phase3-OCR")
MERGED_DIR = BASE / "OCR_output" / "06GeminiOCR_merged"         # 03merge_frames.py 的輸出 (直接改寫)
RAW_DIR = BASE / "OCR_output" / "06GeminiOCR_merged_raw"        # 改寫前的原檔
TITLE_DIR = BASE / "01frames_crop" / "STT_check" / "output"     # <part>/<n>/<start>_<end>_title.csv
LIBRARY_DIR = BASE / "01frames_crop" / "STT_check" / "output_gemini"   # <part>/<n>.csv
BOX_DIR = BASE / "01frames_crop" / "subtitle_boxes"                  # <part>/<n>/<start>_<end>.json (crop_subtitle.py 的方框資料)

SAME_TITLE = 0.8       # 和標題相似度 >= 這個就是標題
TITLE_MIN_SEC = 12     # _title.csv 裡出現這麼久以上的才當作標題 (和 subtitle_ocr.py 的 TITLE_MIN_SEC 相同)
BOX_MARGIN = 15        # 方框資料每 0.5 秒取樣一次，時間前後放寬這麼多格
FOUND = 0.5            # 一行字幕有這個比例的字在另一邊找得到，就算「有」(文字庫錯字多，不能設太高)

CJK = r"\u4e00-\u9fff"
# 職稱的字尾 (名條「職稱 姓名」的職稱)
ROLE_END = (
    "長", "主任", "主委", "委員", "立委", "議員", "代表", "主席", "書記", "參議", "顧問", "發言人", "召集人",
    "候選人", "參選人", "教授", "老師", "醫師", "護理師", "藥師", "律師", "會計師", "技師", "分析師", "策略師",
    "研究員", "預報員", "經理", "專家", "學家", "選手", "教練", "記者", "主播", "作家", "漫畫家", "部落客",
    "民眾", "遊客", "旅客", "家長", "學生", "居民", "縣民", "市民", "里民", "鄉民", "農民", "漁民", "僑胞",
    "業者", "店家", "攤商", "員工", "人士", "人土", "志工", "司機", "廚師", "總裁", "創辦人", "負責人", "協理",
    "總監", "幹事", "警官", "檢察官", "法官", "牧師", "法師", "神父",
)
# 有文字庫確認時用的寬鬆字尾 (多了總統、社工、導演、乘客…)
BROAD_END = ROLE_END + (
    "統", "理", "員", "師", "者", "官", "工", "人", "家", "生", "手", "民", "客", "演", "秘", "祕", "護", "事",
    "主", "管", "友", "婦女", "老闆", "工人", "成員", "學員",
)
NAME = re.compile(rf"[{CJK}]{{2,4}}(·[{CJK}]{{1,6}})?(\([{CJK}]{{1,4}}\))?")   # 姓名 (2~4 字)，可能帶「(英語)」
POLITE = re.compile(rf"[{CJK}]{{1,2}}(先生|小姐|女士|太太|媽媽|爸爸|阿姨|阿伯|阿嬤|阿公|同學)(\([{CJK}]{{1,4}}\))?")
# 常見姓氏 (名條的姓名第一個字要是姓氏；「快速成長」「希望翻轉」這種詞就不會被當成姓名)
SURNAMES = set(
    "陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴周徐蘇葉莊呂江何蕭羅高潘簡朱鍾彭游詹胡施沈余趙盧梁顏柯孫魏翁戴范宋"
    "方鄧杜傅侯曹薛丁卓阮馬董温溫唐藍蔣石古紀姚連馮歐程湯黎田康姜汪白鄒尤巫鐘涂龔嚴韓袁金童陸夏柳凌邵錢伍倪"
    "溫于譚駱熊任甘秦顧毛章史官萬俞雷粘饒張闕凃崔尹孔辛武辜陶段龍韋葛池孟褚殷麥賀賈莫文管關向包丘梅華利裴樊房"
    "全佘左花酈程魯聶耿牛應單晏易靳鮑覃査查喬時強宮景敖仇祝明封符練蒲滕舒冷蘭虞牟戚車鄔習黨岳婁庄商卜晃仝"
)
LANG_TAG = re.compile(rf"\([{CJK}]{{1,6}}\)$")                     # 「溫伯格(英語)」：外國人名不看姓氏
CREDIT_END = re.compile(rf"^[{CJK}/]{{0,6}}(報導|編譯)$")              # 「台東報導」「台北/宜蘭報導」「編譯」
PLACE = re.compile(rf"^[{CJK}]{{2}}$")
SOURCE = "聲音來源"


def plain(text):
    return re.sub(r"\s+", "", text)


def similar(a, b):
    a, b = plain(a), plain(b)
    return a == b or SequenceMatcher(None, a, b, autojunk=False).ratio() >= SAME_TITLE


def covered(a, b):
    """a 的字有多少比例依序出現在 b 裡"""
    a, b = plain(a), plain(b)
    if not a:
        return 1.0
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / len(a)


# ---------------------------------------------------------------- 名條、署名
def name_tag_len(tokens, i, broad=False):
    """只看文字：tokens[i:] 開頭像名條就回傳名條佔幾個 token，不像就回傳 0。"""
    if i + 1 < len(tokens) and tokens[i] == SOURCE:                      # 聲音來源 民宿業者 陳泳全
        k = name_tag_len(tokens, i + 1, broad)
        return 1 + (k or 1)
    if i + 1 >= len(tokens):
        return 0
    role, name = tokens[i], tokens[i + 1]
    if POLITE.fullmatch(name) and len(role) <= 10:                       # 家長 謝小姐、宜蘭縣民 林先生
        return 2
    if (NAME.fullmatch(name) and (name[0] in SURNAMES or "·" in name or LANG_TAG.search(name))
            and role.endswith(BROAD_END if broad else ROLE_END)):
        return 2                                                         # 民進黨立委 王義川
    return 0


def tag_rows_of(library):
    """文字庫裡整列就是名條的列 (例如「遊客 黃先生」「台東縣議長處長 卜敏正」)"""
    rows = []
    for row in library:
        tokens = row.split()
        i = 0
        while (k := name_tag_len(tokens, i, broad=True)):
            i += k
        if tokens and i == len(tokens):
            rows.append(row)
    return rows


def credit_rows_of(library):
    """文字庫裡的記者署名列 (例如「章明哲 台東報導」)"""
    return [row for row in library if is_credit(row.split())]


def is_credit(tokens):
    return len(tokens) >= 2 and CREDIT_END.match(tokens[-1]) and all(NAME.fullmatch(t) for t in tokens[:-1])


def cut_chars(text, k):
    """去掉 text 開頭 k 個非空白字，回傳剩下的 (保留剩下部分原本的空格)"""
    for j, ch in enumerate(text):
        if k == 0:
            return text[j:].strip()
        if not ch.isspace():
            k -= 1
    return ""


def joined_tag_len(text, tags):
    """沒有空格分開的名條 (「遊客蔡先生就剛好來當地」)：去掉空白後，開頭和這段時間畫面上的名條 (clip_tags) 相似
    → 回傳名條佔幾個字。只用畫面上真的有名條的時間，旁白「國防部長顧立雄透露」就不會被切。"""
    p = plain(text)
    best = 0
    for tag in tags:
        if len(tag) > len(p) or p[:2] != tag[:2] or not similar(p[:len(tag)], tag):
            continue
        blocks = [b for b in SequenceMatcher(None, tag, p[:len(tag) + 2], autojunk=False).get_matching_blocks() if b.size]
        best = max(best, len(tag) + blocks[-1].b - blocks[-1].a)         # 名條字數 + Gemini 多 / 少讀的字 (最後一個字讀錯「葉青苣/葉青芪」也照樣切)
    return best


def clip_tags(path):
    """crop_subtitle.py 的方框資料 (subtitle_boxes/<part>/<n>/<stem>.json)：每句字幕的 EasyOCR 文字有空格分開
    (「全國教師工會總聯合會理事長 葉青苣 只要沒有…」)，找出開頭是名條的 → [(起始格, 結束格, 名條去掉空白)]"""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    fps = float(Fraction(data["fps"]))
    out = []
    for sub in data["subs"]:
        tokens, i = sub["text"].split(), 0
        while (k := name_tag_len(tokens, i) or name_tag_len(tokens, i, broad=True)):
            i += k
        if i:
            out.append((sub["start"] * fps, sub["end"] * fps, plain("".join(tokens[:i]))))
    return out


def library_info(library):
    """文字庫 → {"tags": 名條列, "credits": 署名列}；沒有文字庫 → None"""
    if not library:
        return None
    return {"tags": tag_rows_of(library), "credits": credit_rows_of(library)}


def classify(text, lib=None, tags=()):
    """→ (動作, 新文字)。動作："keep"、"credit"、"place"、"date"、"tag" (整句是名條)、"strip" (去掉開頭的名條)
    lib：library_info(文字庫)；None = 沒有文字庫。tags：這段時間畫面上的名條 (clip_tags，去掉空白)。"""
    tag_rows = lib["tags"] if lib else None
    credit_rows = lib["credits"] if lib else None
    tokens = text.split()
    if tokens and tokens[0].startswith("日期"):
        return "date", ""
    if is_credit(tokens) or (credit_rows and any(similar(text, r) for r in credit_rows)):
        return "credit", ""                                              # 「章明哲台東報導」沒空格時靠文字庫
    if len(tokens) == 2 and all(PLACE.match(t) for t in tokens):
        return "place", ""
    i = 0
    while True:
        k = name_tag_len(tokens, i)                                      # 1. 嚴格的職稱字尾
        if not k and tag_rows:
            k = name_tag_len(tokens, i, broad=True)                      # 2. 放寬的字尾 + 文字庫裡有這一行
            if k and not any(similar(" ".join(tokens[i:i + k]), r) for r in tag_rows):
                k = 0
        if not k:
            break
        i += k
    rest = " ".join(tokens[i:])
    while tags and rest and (k := joined_tag_len(rest, tags)):        # 3. 名條和字幕接在一起沒有空格：和畫面上的名條比
        rest = cut_chars(rest, k)
    if rest != text and rest.split() and CREDIT_END.match(rest.split()[0]):
        rest = " ".join(rest.split()[1:])                                # 「薛宜家 謝其文 台北報導 雙鐵聯防…」：署名接著下一句
    if rest == text:
        return "keep", text
    if not rest:
        return "tag", ""
    return "strip", rest


# ---------------------------------------------------------------- 讀寫
def read_segments(path):
    """Gemini 有時用字面上的「\\n」(反斜線 n) 分行 → 換成空格"""
    return [(int(s), int(e), " ".join(t.replace("\\n", " ").split()))
            for s, e, t in re.findall(r"(\d+)-(\d+):[ \t]*(.*)", path.read_text(encoding="utf-8"))]


def read_csv_texts(path, min_sec=0):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r["text"] for r in csv.DictReader(f)
                if r.get("text", "").strip() and (not min_sec or float(r["end"]) - float(r["start"]) >= min_sec)]


def filter_segments(segments, titles, lib, boxes=()):
    """→ (過濾後的區間, log 行, 各動作的次數)。boxes：clip_tags(方框資料)"""
    out, file_log, counts = [], [], {}
    for s, e, text in segments:
        if text in ("NOWORD", "NONE", "UNFOUND") or not text:
            out.append((s, e, text))
            continue
        tags = {t for bs, be, t in boxes if bs - BOX_MARGIN <= e and s <= be + BOX_MARGIN}   # 時間重疊的名條
        action, new = classify(text, lib, tags)
        if new and any(similar(new, t) for t in titles):
            action, new = "title", ""                    # 去掉名條後剩下的和標題比 (名條久了會被當成標題，不能整句比)
        if action != "keep":
            counts[action] = counts.get(action, 0) + 1
            label = {"title": "標題", "credit": "署名", "place": "地點", "date": "日期", "tag": "名條", "strip": "去名條"}[action]
            file_log.append(f"  [{label}] {s}-{e}: {text}" + (f"  →  {new}" if new else ""))
        if new:
            out.append((s, e, new))
    return out, file_log, counts


def to_text(segments):
    return "".join(f"{s}-{e}: {t}\n" for s, e, t in segments)


def digest(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def is_filtered_from(current, raw):
    """沒有 written.json 記錄時 (舊版程式過濾的)：06 的每個區間都在原檔裡、文字是原檔的一部分 → 是過濾過的結果"""
    raw_texts = {(s, e): plain(t) for s, e, t in read_segments(raw)}
    return all((s, e) in raw_texts and plain(t) in raw_texts[(s, e)] for s, e, t in read_segments(current))


def main():
    parts = [p.strip() for p in input("part (例如 13 或 13,14): ").split(",") if p.strip()]
    for part in parts:
        files = sorted((MERGED_DIR / part).glob("*/*_frames.txt"), key=lambda p: (int(p.parent.name), p.name))
        if not files:
            print(f"part {part}：{MERGED_DIR / part} 底下沒有 *_frames.txt")
            continue
        log, counts = [], {"title": 0, "credit": 0, "place": 0, "date": 0, "tag": 0, "strip": 0}
        kept_by_n = {}                                   # <n> -> [(檔名, 文字)]，比對用
        libraries = {}                                   # <n> -> (文字庫, library_info)
        written_path = RAW_DIR / part / "written.json"   # 每個檔案上次寫進 06 的內容 (md5)，用來分辨 06 是不是被 03merge_frames.py 換掉了
        written = json.loads(written_path.read_text(encoding="utf-8")) if written_path.exists() else {}
        for src in files:
            n, stem = src.parent.name, src.name.removesuffix("_frames.txt")
            if n not in libraries:
                library = read_csv_texts(LIBRARY_DIR / part / f"{n}.csv")
                libraries[n] = (library, library_info(library))
            lib = libraries[n][1]
            titles = read_csv_texts(TITLE_DIR / part / n / f"{stem}_title.csv", TITLE_MIN_SEC)

            key = f"{n}/{src.name}"
            current = src.read_text(encoding="utf-8")
            raw = RAW_DIR / part / n / src.name
            # 06 還是上次過濾的結果 → 從原檔重新過濾 (規則改過也會套用新規則)；否則 06 是新的內容 (重新跑過 03merge_frames.py)，當作原檔
            ours = raw.exists() and (written[key] == digest(current) if key in written else is_filtered_from(src, raw))
            if not ours:
                raw.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, raw)                   # 改寫前的原檔
            boxes = clip_tags(BOX_DIR / part / n / f"{stem}.json")
            out, file_log, c = filter_segments(read_segments(raw), titles, lib, boxes)
            if to_text(out) != current:
                src.write_text(to_text(out), encoding="utf-8")
            written[key] = digest(to_text(out))
            for k, v in c.items():
                counts[k] += v
            kept_by_n.setdefault(n, []).extend((src.name, t) for _, _, t in out
                                               if t not in ("NOWORD", "NONE", "UNFOUND") and t)
            if file_log:
                log.append(f"===== {n}/{src.name}")
                log += file_log

        written_path.parent.mkdir(parents=True, exist_ok=True)
        written_path.write_text(json.dumps(written, ensure_ascii=False, indent=0), encoding="utf-8")

        # ---- 比對文字庫
        compare, table, n_missing, n_extra, n_lib = [], [], 0, 0, 0
        for n in sorted(kept_by_n, key=int):
            library, lib = libraries[n]
            if not library:
                continue
            kept = kept_by_n[n]
            # 文字庫裡的名條、署名、地點不算 (06 裡已經刪了)
            library = [l for l in library if classify(l, lib)[0] == "keep"]
            missing = [l for l in library if not any(covered(l, t) >= FOUND for _, t in kept)]
            extra = [(f, t) for f, t in kept
                     if not any(covered(l, t) >= FOUND or covered(t, l) >= FOUND for l in library)]
            n_lib += len(library)
            n_missing += len(missing)
            n_extra += len(extra)
            table.append((len(missing) / max(1, len(library)), n, len(library), len(kept), len(missing), len(extra)))
            if missing or extra:
                compare.append(f"===== {n} (文字庫 {len(library)} 行，06 {len(kept)} 句)")
                compare += [f"  [漏掉] {l}" for l in missing]
                compare += [f"  [多出] {f}: {t}" for f, t in extra]

        total = sum(counts.values())
        no_lib = sorted((n for n, (lib, _) in libraries.items() if not lib), key=int)
        summary = (f"part {part}：{len(files)} 個檔案，改了 {total} 句 (標題 {counts['title']}、署名 {counts['credit']}、"
                   f"地點 {counts['place']}、日期 {counts['date']}、整句名條 {counts['tag']}、去掉開頭名條 {counts['strip']})")
        if n_lib:
            summary += (f"\n  和文字庫比對：文字庫 {n_lib} 行裡 06 找不到 {n_missing} 行 ({n_missing / n_lib:.1%})；"
                        f"06 裡文字庫找不到的句子 {n_extra} 句")
        if no_lib:
            summary += f"\n  沒有文字庫 (STT_check/output_gemini) 的 <n>：{'、'.join(no_lib)} (名條只看文字判斷，也沒有比對)"
        table_text = "\n".join(f"  {n:>4}  文字庫 {lib:4d} 行  06 {kept:4d} 句  漏掉 {miss:4d} ({rate:5.1%})  多出 {extra:4d}"
                                for rate, n, lib, kept, miss, extra in sorted(table, reverse=True))
        log_path = MERGED_DIR / part / "filter_log.txt"
        log_path.write_text(summary + "\n\n#### 各 <n> 和文字庫比對 (漏掉比例由高到低)\n" + table_text
                            + "\n\n#### 過濾\n" + "\n".join(log) + "\n\n#### 比對文字庫\n" + "\n".join(compare) + "\n",
                            encoding="utf-8")
        print(summary)
        print(f"  詳見 {log_path}")


if __name__ == "__main__":
    main()
