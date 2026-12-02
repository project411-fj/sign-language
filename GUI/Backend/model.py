"""模型載入與推論：用 Data Training V2/keyword_predict.py 的 KeywordPredictor (模型定義、正規化、門檻都在裡面)。

輸入是一句的關鍵點序列 (格數, 292)，跟訓練時 Phase5 03segments/ 的 .npy 相同。
"""
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[2] / "Data Training V2"
CONFIG = MODEL_DIR / "keyword_model" / "demo_config.json"

sys.path.insert(0, str(MODEL_DIR))
from keyword_predict import KeywordPredictor  # noqa: E402


def load_model():
    """伺服器啟動時呼叫一次。"""
    return KeywordPredictor(CONFIG)


def predict(model, sequence):
    """一句 → (有把握的詞 [(詞, 分數), ...], 其他可能的詞 [(詞, 分數), ...])。"""
    return model.predict_with_candidates(sequence)
