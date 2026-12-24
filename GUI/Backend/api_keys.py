"""從 Data/API_KEY.txt 讀取金鑰，GUI 和 Data Preparation 的 Gemini 步驟共用。只看這個檔案，不使用環境變數。"""
from pathlib import Path

KEY_FILE = Path(__file__).resolve().parents[2] / "Data" / "API_KEY.txt"
NAMES = ("ANTHROPIC_API_KEY", "GEMINI_API_KEY")

TEMPLATE = """# API 金鑰：貼在等號後面，存檔。GUI 要重新啟動才會用新的金鑰。
# GUI：填一個就可以；兩個都填時使用 Claude。
# 前處理 (Data Preparation 的 Gemini 步驟)：一定要有 Gemini 的金鑰。
# 只會讀這個檔案，不會使用電腦環境變數裡的金鑰；沒有填時程式會顯示錯誤。
# 這個檔案含有金鑰，不要上傳到網路或交給別人。

# Claude
ANTHROPIC_API_KEY=

# Gemini
GEMINI_API_KEY=
"""


def create_template():
    """檔案不存在時建立空白範本；已經有的檔案不會動。回傳是否新建。"""
    if KEY_FILE.exists():
        return False
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(TEMPLATE, encoding="utf-8-sig")
    return True


def read_keys():
    """→ {名稱: 金鑰}，只包含有填的。看不懂的行只印行號，不印內容 (可能是金鑰)。"""
    try:
        text = KEY_FILE.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return {}
    keys = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, equal, value = line.partition("=")
        name, value = name.strip().upper(), value.strip().strip("\"'").strip()
        if not equal or name not in NAMES:
            print(f"{KEY_FILE.name} 第 {number} 行看不懂，已略過 (格式：{NAMES[0]}=金鑰)")
        elif value:
            keys[name] = value
    return keys
