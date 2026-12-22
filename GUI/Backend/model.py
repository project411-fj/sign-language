import sys
from pathlib import Path

# 換模型時，把 Data Training/ 裡的 keyword_model.pt 和產生它的 keyword_predict.py 一起複製到這裡
# (.pt 只有權重，模型結構在 keyword_predict.py，兩個要同一版)；V2 的模型另外需要 keyword_predict_v2.py
WEIGHTS_DIR = Path(__file__).resolve().parent / "models" / "keyword"

sys.path.insert(0, str(WEIGHTS_DIR))
from keyword_predict import KeywordPredictor  # noqa: E402


def load_model():
    """伺服器啟動時呼叫一次。"""
    return KeywordPredictor(next(WEIGHTS_DIR.glob("*.pt")))


def predict(model, sequence):
    """一句 → (有把握的詞 [(詞, 分數), ...], 其他可能的詞 [(詞, 分數), ...])。"""
    return model.predict_with_candidates(sequence)
