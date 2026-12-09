"""模型載入與推論：用 Data Training V2/keyword_predict.py 的 KeywordPredictor (模型定義、正規化、門檻都在裡面)。

模型檔：GUI/Backend/models/keyword/ 裡唯一的 .pt
    (data_train.ipynb 第 5 步打包的 keyword_model.pt：權重、詞彙、門檻、正規化都在這一個檔案裡)
輸入是一句的關鍵點序列 (格數, 292)，跟訓練時 Phase5 03segments/ 的 .npy 相同。
"""
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[2] / "Data Training V2"   # keyword_predict.py 所在的資料夾
WEIGHTS_DIR = Path(__file__).resolve().parent / "models" / "keyword"

sys.path.insert(0, str(MODEL_DIR))
from keyword_predict import KeywordPredictor  # noqa: E402


def load_model():
    """伺服器啟動時呼叫一次。"""
    return KeywordPredictor(next(WEIGHTS_DIR.glob("*.pt")))


def predict(model, sequence):
    """一句 → (有把握的詞 [(詞, 分數), ...], 其他可能的詞 [(詞, 分數), ...])。"""
    return model.predict_with_candidates(sequence)
