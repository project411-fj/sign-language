import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

VERSION = 3
DEFAULT_BUNDLE = Path(__file__).resolve().parent / "keyword_model" / "keyword_model.pt"
V2_PREDICT = Path(__file__).resolve().parent.parent / "Data Training V2" / "keyword_predict.py"

BASE_DIM = 156
LEFT, RIGHT = slice(0, 63), slice(63, 126)          # 各 21 點 (x, y, z)，以手腕為原點
LEFT_FLAG, RIGHT_FLAG = 126, 127                    # 左手、右手有沒有偵測到
POSE = slice(128, 155)                              # 9 點 (x, y, conf)：鼻、左右肩、左右肘、左右腕、左右髖
POSE_FLAG = 155
FLAG_DIMS = [LEFT_FLAG, RIGHT_FLAG, POSE_FLAG]
POSE_MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7]           # 左右對調後 9 個 pose 點的新順序
# 速度只算座標：雙手 126 維 + pose 的 (x, y) 18 維 (信心值的變化沒意義)
VEL_DIMS = np.r_[0:126, [128 + 3 * k + c for k in range(9) for c in (0, 1)]]
VEL_DIM = len(VEL_DIMS)                             # 144


def to_base(arr):
    """(T, 156) 或 (T, 292) → (T, 156) float32。"""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < BASE_DIM:
        raise ValueError(f"輸入應該是 (格數, 156) 或 (格數, 292)，收到 {arr.shape}")
    return arr[:, :BASE_DIM]


def valid_mask(arr):
    """(T, 156) 的 bool：每一維是不是真的有偵測到。旗標本身永遠算有效。"""
    m = np.ones(arr.shape, dtype=bool)
    m[:, LEFT] = arr[:, [LEFT_FLAG]] > 0.5
    m[:, RIGHT] = arr[:, [RIGHT_FLAG]] > 0.5
    point_ok = (arr[:, POSE].reshape(-1, 9, 3)[:, :, 2] > 0) & (arr[:, [POSE_FLAG]] > 0.5)
    m[:, POSE] = np.repeat(point_ok, 3, axis=1)
    return m


def make_features(raw, mean, std, vel_std, use_velocity=True):
    """原始 (T, 156) → (標準化後的特徵 (T, 156[+144]), 座標有效遮罩 (T, 156))。
    沒偵測到的一律 0；速度 = 標準化座標的前後格差，前後兩格都有偵測到才算，再除以訓練集的 vel_std。"""
    m = valid_mask(raw)
    x = np.where(m, (raw - mean) / std, 0.0).astype(np.float32)
    if not use_velocity:
        return x, m
    xv, mv = x[:, VEL_DIMS], m[:, VEL_DIMS]
    vel = np.zeros_like(xv)
    if len(x) > 1:
        vel[1:] = np.where(mv[1:] & mv[:-1], xv[1:] - xv[:-1], 0.0) / vel_std
    return np.concatenate([x, vel], axis=1).astype(np.float32), m


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=4000):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)]


class ConvModule(nn.Module):
    """LayerNorm → 逐點 (GLU) → 深度卷積 (時間軸) → LayerNorm → SiLU → 逐點，殘差連接。
    抓「幾格之內」的手形 / 動作變化；padding 的格在卷積前先設成 0。"""

    def __init__(self, d_model, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        y = F.glu(self.pw1(self.norm(x)), dim=-1).masked_fill(pad_mask.unsqueeze(-1), 0.0)
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        y = self.pw2(F.silu(self.norm2(y)))
        return x + self.drop(y)


class SignKeywordNet(nn.Module):
    """輸入投影 → N 層 (卷積模組 + Transformer 層) → 兩個輸出：
    分類層：整段特徵 (平均 + 注意力加權) → 每個關鍵詞一個分數
    CTC 層：每一格 → 「blank 或哪個關鍵詞」"""

    def __init__(self, n_keywords, feat_dim, d_model, n_heads, n_layers, ff_dim, conv_kernel, dropout):
        super().__init__()
        self.src_proj = nn.Sequential(
            nn.Linear(feat_dim, d_model), nn.LayerNorm(d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, d_model),
        )
        self.pos = PositionalEncoding(d_model)
        self.convs = nn.ModuleList(ConvModule(d_model, conv_kernel, dropout) for _ in range(n_layers))
        self.attns = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout, batch_first=True, norm_first=True)
            for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * d_model), nn.Dropout(dropout), nn.Linear(2 * d_model, n_keywords))
        self.ctc_head = nn.Linear(d_model, n_keywords + 1)

    def forward(self, src, src_mask):
        h = self.pos(self.src_proj(src))
        for conv, attn in zip(self.convs, self.attns):
            h = attn(conv(h, src_mask), src_key_padding_mask=src_mask)
        h = self.norm(h)
        valid = (~src_mask).unsqueeze(-1).float()
        mean = (h.float() * valid).sum(1) / valid.sum(1).clamp(min=1)
        w = self.attn_pool(h).squeeze(-1).float().masked_fill(src_mask, float("-inf")).softmax(-1)
        attended = (w.unsqueeze(-1) * h.float()).sum(1)
        logits = self.head(torch.cat([mean, attended], dim=-1))
        return logits.float(), self.ctc_head(h).float()


def build_model(n_keywords, cfg):
    m = cfg["model"]
    return SignKeywordNet(n_keywords, cfg["feat_dim"], m["d_model"], m["n_heads"], m["n_layers"],
                          m["ff_dim"], m["conv_kernel"], m["dropout"])


def stage_score(cls_prob, ctc_det, ctc_weight):
    """一個階段的分數：有訓練 CTC 時 = 分類層機率與 CTC 偵測分數的平均，否則只用分類層。"""
    return (cls_prob + ctc_det) / 2 if ctc_weight > 0 else cls_prob


def combine(stage2_list, stage1, stage1_weight):
    """多個 seed 的第二階段平均，再跟第一階段 (已取出最終詞彙的欄位) 加權平均。"""
    s2 = np.mean(stage2_list, axis=0)
    return s2 if stage1 is None or stage1_weight == 0 else (1 - stage1_weight) * s2 + stage1_weight * stage1


def calibrate(scores, a, b):
    """每個詞的 Platt scaling：sigmoid(a * logit(分數) + b)。"""
    s = np.clip(scores, 1e-6, 1 - 1e-6)
    z = np.log(s / (1 - s))
    return 1.0 / (1.0 + np.exp(-(a * z + b)))


def export_bundle(out_path, config, mean, std, vel_std, stage1_state, stage2_states, calib_a=None, calib_b=None):
    """把設定、正規化、所有權重、校準參數打包成單一 .pt (GUI 後端讀的就是它)。"""
    bundle = {
        "config": {**config, "version": VERSION},
        "mean": torch.as_tensor(mean), "std": torch.as_tensor(std), "vel_std": torch.as_tensor(vel_std),
        "stage1": stage1_state,
        "stage2": list(stage2_states),
        "calib_a": None if calib_a is None else torch.as_tensor(calib_a),
        "calib_b": None if calib_b is None else torch.as_tensor(calib_b),
    }
    torch.save(bundle, out_path)
    return Path(out_path)


def _load_v2(path, device):
    spec = importlib.util.spec_from_file_location("keyword_predict_v2", V2_PREDICT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KeywordPredictor(path, device)


class KeywordPredictor:
    def __new__(cls, path=DEFAULT_BUNDLE, device=None):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}：請先執行 data_train.ipynb 產生 keyword_model.pt")
        cfg = torch.load(path, map_location="cpu", weights_only=True)["config"] if path.suffix == ".pt" else {}
        if cfg.get("version") != VERSION:                # V2 打包的模型 → 交給 V2 的程式
            if not V2_PREDICT.exists():
                raise RuntimeError(f"{path} 是 V2 的模型，但找不到 {V2_PREDICT}")
            return _load_v2(path, device)
        return super().__new__(cls)

    def __init__(self, path=DEFAULT_BUNDLE, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        bundle = torch.load(path, map_location=self.device, weights_only=True)
        cfg = self.cfg = bundle["config"]
        self.mean, self.std = bundle["mean"].cpu().numpy(), bundle["std"].cpu().numpy()
        self.vel_std = bundle["vel_std"].cpu().numpy()
        self.keywords = cfg["keywords"]
        self.threshold = cfg["threshold"]
        self.max_words = cfg["max_words"]
        self.show_words = cfg.get("show_words", 5)
        self.calib = (None if bundle["calib_a"] is None
                      else (bundle["calib_a"].cpu().numpy(), bundle["calib_b"].cpu().numpy()))

        def load(n_outputs, state):
            model = build_model(n_outputs, cfg).to(self.device)
            model.load_state_dict(state)
            return model.eval()

        self.stage2 = [load(len(self.keywords), s) for s in bundle["stage2"]]
        ens = cfg.get("ensemble") if cfg.get("ensemble", {}).get("weight", 0) > 0 else None
        self.stage1 = load(ens["n_keywords"], bundle["stage1"]) if ens else None
        self.stage1_columns = np.array(ens["columns"]) if ens else None
        self.stage1_weight = ens["weight"] if ens else 0.0

    def preprocess(self, arr):
        raw = to_base(arr)[::self.cfg["frame_stride"]]
        x, _ = make_features(raw, self.mean, self.std, self.vel_std, self.cfg["use_velocity"])
        return x[:self.cfg["max_frames"]]

    @torch.no_grad()
    def scores(self, npy, calibrated=True):
        """每個關鍵詞的分數 (預設是校準後的分數，門檻就是作用在它上面)。npy 可以是路徑或陣列。"""
        arr = np.load(npy) if isinstance(npy, (str, Path)) else npy
        x = torch.from_numpy(self.preprocess(arr)).unsqueeze(0).to(self.device)
        mask = torch.zeros(1, x.size(1), dtype=torch.bool, device=self.device)
        s2 = []
        for model in self.stage2:
            logits, ctc_logits = model(x, mask)
            s2.append(stage_score(torch.sigmoid(logits)[0].cpu().numpy(),
                                  ctc_logits.softmax(-1)[0, :, 1:].amax(0).cpu().numpy(), self.cfg["stage2_ctc_weight"]))
        s1 = None
        if self.stage1 is not None:
            logits, _ = self.stage1(x, mask)
            s1 = torch.sigmoid(logits)[0].cpu().numpy()[self.stage1_columns]
        s = combine(s2, s1, self.stage1_weight)
        if calibrated and self.calib is not None:
            s = calibrate(s, *self.calib)
        return s

    def predict(self, npy, threshold=None, max_words=None):
        """回傳 [(詞, 分數), ...]，依分數由高到低；沒有任何詞超過門檻就回傳 []。"""
        threshold = self.threshold if threshold is None else threshold
        max_words = self.max_words if max_words is None else max_words
        s = self.scores(npy)
        order = [j for j in np.argsort(-s) if s[j] >= threshold][:max_words]
        return [(self.keywords[j], float(s[j])) for j in order]

    def predict_with_candidates(self, npy, threshold=None, show_words=None):
        """兩層輸出：(有把握的詞, 其他可能的詞)。其他可能 = 沒超過門檻、但分數最高的幾個，補到合計 show_words 個。"""
        threshold = self.threshold if threshold is None else threshold
        show_words = self.show_words if show_words is None else show_words
        s = self.scores(npy)
        order = list(np.argsort(-s))
        confident = [j for j in order if s[j] >= threshold][:min(self.max_words, show_words)]
        others = [j for j in order if j not in confident][:max(0, show_words - len(confident))]
        return ([(self.keywords[j], float(s[j])) for j in confident],
                [(self.keywords[j], float(s[j])) for j in others])


def main(paths):
    if not paths:
        print(__doc__)
        return
    predictor = KeywordPredictor()
    print(f"門檻 {predictor.threshold:.2f}，每句顯示 {predictor.show_words} 個詞")
    for path in paths:
        confident, others = predictor.predict_with_candidates(path)
        fmt = lambda words: "、".join(f"{w} ({p:.2f})" for w, p in words)
        print(path)
        print(f"  有把握：{fmt(confident) if confident else '無'}")
        print(f"  其他可能：{fmt(others) if others else '無'}")


if __name__ == "__main__":
    main(sys.argv[1:])
