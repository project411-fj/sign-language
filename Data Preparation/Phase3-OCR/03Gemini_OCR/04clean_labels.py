import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from tqdm import tqdm

# ========== 設定 ==========
BASE = Path("Data Preparation/Phase3-OCR/OCR_output")
INPUT_DIR = BASE / "06GeminiOCR_merged"
OUTPUT_DIR = BASE / "07GeminiOCR_clean"
SIMILARITY = 0.8       # 清完後相鄰行相似度 >= 這個值就合併
OVERLAY_MIN = 3        # 開頭：同一段文字接在幾句互不相關的字幕前面，才判定是名牌
OVERLAY_MIN_TAIL = 2   # 結尾：新聞標題常只跨 2 句字幕，門檻較低（開頭用 2 會誤判字幕第一行）
OVERLAY_LEN = 6        # 標題/名牌至少幾個字（不含空白）
KEEP = set()           # 誤判時把「原始那一行的文字」加進來，就不會被動到

CJK = r"一-鿿"
PLACES = ("台北|臺北|新北|基隆|桃園|新竹|苗栗|台中|臺中|彰化|南投|雲林|嘉義|台南|臺南|高雄|屏東|"
          "宜蘭|花蓮|台東|臺東|澎湖|金門|馬祖|連江")
PLACE_RE = re.compile(rf"^(?:{PLACES})(?:[縣市])?$")
CREDIT_PLACES = PLACES + "|北部|中部|南部|東部"

# 署名：<姓名…> 台北報導 / 台北/新北報導 / 台北-台東報導 / 綜合報導 / 整理報導 / 泰國曼谷報導 / 日本愛知採訪報導 / 編譯
NAME = rf"[{CJK}]{{2,4}}"
CREDIT_PLACE = rf"(?:{CREDIT_PLACES})(?:[/／\-](?:{CREDIT_PLACES}))*報導"
CREDIT_ANY = rf"(?:{CREDIT_PLACE}|綜合報導|整理報導|[{CJK}]{{2,6}}採訪報導|(?![{CJK}]*(?:時報|媒|社|報報))[{CJK}]{{2,4}}報導|編譯)"
CREDIT_LINE = re.compile(rf"^(?:\S{{0,8}}記者\s+)?(?:{NAME}\s+){{1,5}}(?:[{CJK}]{{2,3}})?{CREDIT_ANY}(?:\s+|$)")   # 有姓名在前
CREDIT_BARE = re.compile(rf"^(?:[{CJK}]{{2,3}})?{CREDIT_PLACE}(?:\s+|$)")                     # 只有地名報導

SOURCE_RE = re.compile(r"^(?:畫面提供|畫面來源|畫面翻攝(?:自網路)?|影片提供|資料來源)[:：]?\s*\S*\s*")
VOICE_RE = re.compile(r"^(?:聲音來源|聲源|電話訪問)[:：]?\s*")
LANG = r"(?:[台華英日韓法德西俄泰越印外客粵閩]語|原住民族語|[一-鿿]{0,4}手語|[一-鿿]{0,4}手話)"
TAG = rf"\((?:{LANG}(?:\+{LANG})*|畫面翻攝自網路)\)"
TAG_TOKEN = re.compile(rf"^[^()\s]+(?:{TAG})(?:\(\d{{1,2}}/\d{{1,2}}\))?$"          # 鄭麗文(台語+華語)(09/30)
                       rf"|^[一-鿿]{{2,4}}(?<![天日週晚早])\(\d{{1,2}}/\d{{1,2}}\)$")  # 蕭美琴(10/26)
SOUND_RE = re.compile(r"[(（][^()（）\s]{0,14}(?:聲|音|音樂|音效)[)）]")
ROLE_END = re.compile(
    r"(?:長|員|師|者|生|人|委|主席|主任|教授|發言人|候選人|參選人|當選人|民眾|遊客|旅客|乘客|家長|患者|"
    r"代表|經理|議員|立委|顧問|專家|居民|業者|店家|老闆|攤商|車主|家屬|志工|學生|校友|司機|農民|漁民|"
    r"作家|導演|演員|歌手|選手|教練|律師|法官|檢察官|醫生|老師|長輩|阿嬤|阿公|爸爸|媽媽|太太|"
    r"總監|總裁|主播|記者|主持人|示範者|官員|幹部|市民|縣民|鄉民|村民|里民|僑胞|網友|工人|職員|店員|"
    r"研究員|分析師|創辦人|負責人|董事|理事|監事|書記長|總統|首相|總理)(?:\([^()]*\))?$")
NAME_TOKEN = re.compile(rf"^(?:[{CJK}·．]{{2,4}}|[{CJK}]{{1,2}}(?:先生|小姐|女士|太太|媽媽|阿姨|伯伯))(?:\([^()]*\))*$")
NOT_NAME = re.compile(r"[的了是在也都就說有要會不這那我你他們表示指出認為強調提醒]")
NOT_TITLE = re.compile(r"[的之和與及以讓將由在為有從對此些少殺認吸提端觸跨某]")
HONORIFIC = re.compile(rf"^[{CJK}]{{1,2}}(?:先生|小姐|女士|太太)(?:\([^()]*\))*$")
LOGO = set()           # 單獨的「公視」「以」多半是字幕片段（例如 和 / 公視 / 也風光奪下…），不刪


GLUED_TITLE_NAME = re.compile(rf"^[{CJK}/]{{2,16}}(?:長|委|員|師|主任|代表|志工)[{CJK}]{{2,3}}$")   # 勞動部長洪申翰


def looks_like_label(r):
    """結尾只有 2 句時，前面那段若像名牌/地名，被重複的其實是字幕本身（例如 前總統 蔡英文 + 字幕）。"""
    r = r.replace(" ", "")
    if re.match(r"(?:至於|而|另外|此外|不過|但|也|就|對於|針對|包括|像是|其中|由於|因為|如果|在)", r):
        return False   # 句子開頭的連接詞 → 是字幕，不是名牌（至於中小學老師…）
    return (len(r) <= 4 or bool(ROLE_END.search(r)) or bool(PLACE_RE.match(r))
            or bool(GLUED_TITLE_NAME.match(r)) or r.endswith(("簡報", "同事", "影片")))


def similar(a, b):
    a, b = a.replace(" ", ""), b.replace(" ", "")
    return a == b or SequenceMatcher(None, a, b).ratio() >= SIMILARITY


def strip_head(t):
    """反覆去掉開頭的標籤，回傳 (新文字, 套用的規則列表)。"""
    rules = []
    while True:
        old = t
        if m := CREDIT_LINE.match(t) or CREDIT_BARE.match(t):
            t, r = t[m.end():], "署名"
        elif m := SOURCE_RE.match(t):
            t, r = t[m.end():], "畫面來源"
        elif m := VOICE_RE.match(t):
            t, r = t[m.end():], "聲音來源"
        elif " vs. " in t[:40] or " vs " in t[:40]:
            t, r = re.split(r"\s+vs\.?\s+", t, maxsplit=1)[1], "vs.名牌"
        else:
            toks = t.split(" ")
            # (台語)、(英語)、(09/30) 這類名牌：去掉到那個 token 為止
            k = next((i for i, w in enumerate(toks[:4]) if TAG_TOKEN.match(w)), None)
            if k is not None:
                t, r = " ".join(toks[k + 1:]), "語言名牌"
            # 職稱 + 姓名
            elif (len(toks) >= 2 and ROLE_END.search(toks[0]) and not NOT_TITLE.search(toks[0])
                  and NAME_TOKEN.match(toks[1]) and (HONORIFIC.match(toks[1]) or not ROLE_END.search(toks[1]))
                  and not NOT_NAME.search(re.sub(r"\(.*", "", toks[1]))):
                t, r = " ".join(toks[2:]), "職稱+姓名"
            # vs. 後面只剩職稱（主治醫師 vs. 興大獸醫系學生 …）
            # vs. / 聲音來源 後面只剩職稱、沒有姓名（主治醫師 vs. 興大獸醫系學生 …、聲音來源 工務所人員 …）
            elif rules and rules[-1] in ("vs.名牌", "聲音來源") and not NOT_TITLE.search(toks[0]) and (
                    ROLE_END.search(toks[0]) or re.fullmatch(rf"[{CJK}]{{2,8}}[副次總]", toks[0])):
                t, r = " ".join(toks[1:]), rules[-1]
            # 地點標籤：台南 且… （下一個 token 也是地名就當作天氣地區列表，保留）
            elif (len(toks) >= 2 and PLACE_RE.match(toks[0])
                  and not re.match(rf"^(?:{PLACES})", toks[1])
                  and not re.match(r"^(?:[縣市]|地區|一帶|以北|以南|山區|沿海|及|和|跟|與|為|有|今|明|多雲|晴|陰|雨)", toks[1])
                  and len(toks[1]) > 3):
                t, r = " ".join(toks[1:]), "地點標籤"
            else:
                break
        t = t.strip()
        rules.append(r)
        if t == old:
            break
    return t, rules


def whole_line_junk(t):
    toks = t.split()
    if t in LOGO or t == "NOWORD":
        return "NOWORD/台標"
    if toks and all(PLACE_RE.match(w) or (i > 0 and len(w) <= 3 and re.fullmatch(f"[{CJK}]+", w))
                    for i, w in enumerate(toks)) and len(toks) <= 2 and PLACE_RE.match(toks[0]):
        return "只有地名"
    if re.fullmatch(r"[\W_]*", t):
        return "空白/符號"
    return None


def find_overlays(texts):
    """找出同一段文字接在 OVERLAY_MIN 句以上互不相關字幕前/後的 → 標題或名牌。"""
    found = {"head": set(), "tail": set()}
    for side in ("head", "tail"):
        rests = defaultdict(list)
        for t in set(texts):
            toks = t.split(" ")
            for k in range(1, min(len(toks), 7)):
                part = " ".join(toks[:k]) if side == "head" else " ".join(toks[-k:])
                rest = " ".join(toks[k:]) if side == "head" else " ".join(toks[:-k])
                if len(part.replace(" ", "")) >= OVERLAY_LEN and rest and "(" not in part and ")" not in part:
                    rests[part].append(rest.replace(" ", ""))
        for part, rs in rests.items():
            clusters = []   # 互相包含或相似的歸成同一群（例如輪流換行的兩行字幕）
            for r in sorted(set(rs), key=len):
                for c in clusters:
                    if any(r in x or x in r or SequenceMatcher(None, r, x).ratio() >= 0.6 for x in c):
                        c.append(r)
                        break
                else:
                    clusters.append([r])
            n = len(clusters)
            if n >= OVERLAY_MIN or (side == "tail" and n >= OVERLAY_MIN_TAIL
                                    and not any(looks_like_label(r) for r in rs)):
                found[side].add(part)
    # 只保留最長的（短的通常是長的一部分）
    for side in found:
        found[side] = sorted(found[side], key=lambda p: -len(p))
    return found


def strip_overlays(t, overlays):
    rules = []
    for p in overlays["head"]:
        if t == p:
            return "", ["標題/名牌"]
        if t.startswith(p + " "):
            t = t[len(p) + 1:]
            rules.append("開頭名牌(重複)")
            break
    for p in overlays["tail"]:
        if t == p:
            return "", ["標題/名牌"]
        if t.endswith(" " + p):
            t = t[:-len(p) - 1]
            rules.append("結尾標題(重複)")
            break
    return t, rules


def clean_text(t, overlays):
    if t in KEEP:
        return t, []
    rules = []
    if r := whole_line_junk(t):
        return "", [r]
    t = t.replace("ㄧ", "一")
    t2 = SOUND_RE.sub("", t).strip()
    t2 = re.sub(r"\s{2,}", " ", t2)
    if t2 != t:
        rules.append("聲音標註")
        t = t2
    t, r1 = strip_head(t)
    t, r2 = strip_overlays(t, overlays)
    if r2 and t and HONORIFIC.match(t.split(" ")[0]):   # 名牌後面接的 林女士 / 陳小姐(台語)
        t = t.split(" ", 1)[1] if " " in t else ""
    t, r3 = strip_head(t) if r2 else (t, [])
    rules += r1 + r2 + r3
    # 整個 token 被括號包住 → 去掉括號（對話者的提問/回答）
    t2 = re.sub(r"(?:(?<=\s)|^)\(([^()]+)\)(?=\s|$)", r"\1", t)
    if t2 != t:
        rules.append("去括號")
        t = t2
    t = re.sub(r"\s{2,}", " ", t).strip()
    if t and "去括號" not in rules and (r := whole_line_junk(t)):
        return "", rules + [r]
    return t, rules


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


def main():
    answer = input("part（可一次多個，例如 16,17,18、16-20 或 all）: ")
    for num in parse_parts(answer, INPUT_DIR):
        if not (INPUT_DIR / num).is_dir():
            print(f"跳過 part {num}：找不到 {INPUT_DIR / num}")
            continue
        run_part(num)


def run_part(num):
    files = sorted((INPUT_DIR / num).glob("*/*_frames.txt"), key=lambda p: (int(p.parent.name), p.name))
    log_path = OUTPUT_DIR / num / "clean_log.txt"
    before = after = changed = 0
    rule_count = defaultdict(int)
    log = []
    for src in tqdm(files, desc=f"part {num}", unit="file"):
        rows = [(int(s), int(e), t.strip())
                for s, e, t in re.findall(r"(\d+)-(\d+):[ \t]*(.*)", src.read_text(encoding="utf-8"))]
        before += len(rows)
        overlays = find_overlays([strip_head(t)[0] for _, _, t in rows])   # 先去掉名牌再找重複的標題

        file_log = [f"  [偵測到標題/名牌] 開頭：{p}" for p in overlays["head"]]
        file_log += [f"  [偵測到標題/名牌] 結尾：{p}" for p in overlays["tail"]]
        segments = []   # [起始幀, 結束幀, {文字: 幀數}]
        for s, e, t in rows:
            new, rules = clean_text(t, overlays)
            if new != t:
                changed += 1
                for r in dict.fromkeys(rules):
                    rule_count[r] += 1
                file_log.append(f"  {s}-{e}: {t}\n    → {new or '（刪除）'}    [{'、'.join(dict.fromkeys(rules))}]")
            if not new:
                continue
            if segments and similar(new, max(segments[-1][2], key=segments[-1][2].get)):
                segments[-1][1] = e
                segments[-1][2][new] = segments[-1][2].get(new, 0) + e - s + 1
            else:
                segments.append([s, e, {new: e - s + 1}])
        after += len(segments)
        if len(file_log) > 0:
            log.append(f"===== {src.parent.name}/{src.name} =====")
            log += file_log
            log.append("")

        out = OUTPUT_DIR / num / src.parent.name / src.name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(f"{s}-{e}: {max(v, key=v.get)}\n" for s, e, v in segments), encoding="utf-8")

    summary = "、".join(f"{r} {n}" for r, n in sorted(rule_count.items(), key=lambda x: -x[1]))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f"part {num}：改動 {changed} 行，行數 {before} → {after}\n各規則：{summary}\n\n"
                        + "\n".join(log), encoding="utf-8")
    print(f"part {num}：{len(files)} 個檔案，改動 {changed} 行，行數 {before} → {after}")
    print(f"各規則：{summary}")
    print(f"詳見 {log_path}")


if __name__ == "__main__":
    main()
