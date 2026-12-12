import os
import time
import json
import math
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb
import shap

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings("ignore")

SEED = 42
def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

BASE_DIR = "/root/autodl-tmp/mer_paper"
DEAM_CSV = os.path.join(BASE_DIR, "data/DEAM/deam_song_level_features.csv")
PMEMO_CSV = os.path.join(BASE_DIR, "data/PMEmo2019/pmemo_song_level_520_eda.csv")
PMEMO_NPZ = os.path.join(BASE_DIR, "data/PMEmo2019/pmemo_dynamic_seq.npz")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RES_DIR, exist_ok=True)


# ============================================================
# Utility metrics & statistical tests
# ============================================================
def eval_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        pcc = 0.0
    else:
        pcc = float(stats.pearsonr(y_true, y_pred)[0])
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "PCC": pcc}


def summarize_folds(fold_list):
    out = {}
    for k in ["R2", "RMSE", "MAE", "PCC"]:
        vals = [f[k] for f in fold_list]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)), "folds": vals}
    return out


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def measure_latency_ms(model, sample_inputs, n_runs=100):
    model.eval()
    with torch.no_grad():
        for _ in range(10):
            _ = model(*sample_inputs)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = model(*sample_inputs)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / n_runs
    return float(dt)


# ============================================================
# Load & align datasets
# ============================================================
print("\n[1/6] Loading and aligning DEAM and PMEmo datasets...")
deam_df = pd.read_csv(DEAM_CSV)
pmemo_df = pd.read_csv(PMEMO_CSV)

common_cols = sorted([c for c in deam_df.columns if c.endswith("_over_time") and c in pmemo_df.columns])
mean_cols = [c for c in common_cols if c.endswith("__mean_over_time")]
std_cols = [c for c in common_cols if c.endswith("__std_over_time")]
eda_cols = sorted([c for c in pmemo_df.columns if c.startswith("eda_")])

assert len(common_cols) == 520, f"Expected 520 common cols, got {len(common_cols)}"
assert len(mean_cols) == 260 and len(std_cols) == 260

# Reorder common_cols so first 260 are mean_over_time, next 260 are std_over_time (exact matched order)
base_names = [c[:-len("__mean_over_time")] for c in mean_cols]
std_cols_ordered = [f"{b}__std_over_time" for b in base_names]
ordered_520 = mean_cols + std_cols_ordered

# DEAM targets normalized from [1, 9] -> [0, 1]
X_deam = deam_df[ordered_520].values.astype(np.float32)
Y_deam = np.stack([
    (deam_df["valence_mean"].values - 1.0) / 8.0,
    (deam_df["arousal_mean"].values - 1.0) / 8.0,
], axis=1).astype(np.float32)

# PMEmo targets already in [0, 1]
X_pmemo_ac = pmemo_df[ordered_520].values.astype(np.float32)
X_pmemo_eda = pmemo_df[eda_cols].values.astype(np.float32)
Y_pmemo = np.stack([
    pmemo_df["Valence(mean)"].values,
    pmemo_df["Arousal(mean)"].values,
], axis=1).astype(np.float32)

# Replace any inf/nan defensively
X_deam = np.nan_to_num(X_deam, nan=0.0, posinf=0.0, neginf=0.0)
X_pmemo_ac = np.nan_to_num(X_pmemo_ac, nan=0.0, posinf=0.0, neginf=0.0)
X_pmemo_eda = np.nan_to_num(X_pmemo_eda, nan=0.0, posinf=0.0, neginf=0.0)

print(f"   DEAM:  N={len(X_deam)}, D_ac={X_deam.shape[1]}, V={Y_deam[:,0].mean():.3f}+/-{Y_deam[:,0].std():.3f}, A={Y_deam[:,1].mean():.3f}+/-{Y_deam[:,1].std():.3f}")
print(f"   PMEmo: N={len(X_pmemo_ac)}, D_ac={X_pmemo_ac.shape[1]}, D_eda={X_pmemo_eda.shape[1]}, V={Y_pmemo[:,0].mean():.3f}+/-{Y_pmemo[:,0].std():.3f}, A={Y_pmemo[:,1].mean():.3f}+/-{Y_pmemo[:,1].std():.3f}")

# Feature family categorization for explainability
def feature_family(col_name):
    c = col_name.lower()
    if c.startswith("eda_"):
        return "Physiological (EDA)"
    if any(k in c for k in ["f0", "voicing", "jitter", "shimmer", "loghnr"]):
        return "Pitch & Voice Quality"
    if any(k in c for k in ["mfcc"]):
        return "Cepstral (MFCC)"
    if any(k in c for k in ["rmsenergy", "audspec_length", "audspecrasta", "zcr", "energy"]):
        return "Energy & Loudness"
    if any(k in c for k in ["pcm_fftmag", "spectral", "psysharpness", "fband", "rolloff", "flux", "centroid", "entropy", "slope", "variance", "skewness", "kurtosis"]):
        return "Spectral & Timbral"
    return "Other Acoustic"


# ============================================================
# Neural Network Architectures (PyTorch 1.7.0 compatible)
# ============================================================
class JointVAPCCLoss(nn.Module):
    def __init__(self, pcc_weight=0.25):
        super().__init__()
        self.pcc_weight = pcc_weight

    def forward(self, pred, target):
        mse = F.smooth_l1_loss(pred, target, beta=0.1)
        if self.pcc_weight <= 0.0 or pred.shape[0] < 4:
            return mse
        loss_pcc = 0.0
        for d in range(pred.shape[-1]):
            p = pred[..., d].reshape(-1)
            t = target[..., d].reshape(-1)
            vp = p - p.mean()
            vt = t - t.mean()
            denom = torch.sqrt((vp ** 2).sum() * (vt ** 2).sum() + 1e-8)
            r = (vp * vt).sum() / denom
            loss_pcc = loss_pcc + (1.0 - r)
        return mse + self.pcc_weight * (loss_pcc / pred.shape[-1])


class ResidualMLP(nn.Module):
    def __init__(self, in_dim, out_dim=2, hidden=256, dropout=0.3):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.block1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.block2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
        return torch.sigmoid(self.head(self.norm(h)))


class SpectralCNN1D(nn.Module):
    def __init__(self, in_dim, out_dim=2, dropout=0.3):
        super().__init__()
        # Treat acoustic vector as 2-channel 1D sequence (mean stream & std stream) if 520, else 1-channel
        self.dual = (in_dim == 520)
        ch_in = 2 if self.dual else 1
        self.conv = nn.Sequential(
            nn.Conv1d(ch_in, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, out_dim))

    def forward(self, x):
        if self.dual:
            z = torch.stack([x[:, :260], x[:, 260:]], dim=1)
        else:
            z = x.unsqueeze(1)
        h = self.conv(z).squeeze(-1)
        return torch.sigmoid(self.head(h))


class FTTransformerNet(nn.Module):
    """Feature-Group Tokenizer Transformer (PyTorch 1.7 compatible: S, B, E)."""
    def __init__(self, in_dim, out_dim=2, n_tokens=8, d_model=128, nhead=4, num_layers=2, dropout=0.25):
        super().__init__()
        self.n_tokens = n_tokens
        self.chunk = int(math.ceil(in_dim / n_tokens))
        self.pad_dim = self.chunk * n_tokens - in_dim
        self.token_projs = nn.ModuleList([nn.Sequential(nn.Linear(self.chunk, d_model), nn.LayerNorm(d_model)) for _ in range(n_tokens)])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Parameter(torch.randn(n_tokens + 1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, out_dim))

    def forward(self, x):
        if self.pad_dim > 0:
            x = F.pad(x, (0, self.pad_dim))
        B = x.size(0)
        tokens = []
        for i in range(self.n_tokens):
            tok = x[:, i * self.chunk:(i + 1) * self.chunk]
            tokens.append(self.token_projs[i](tok))
        seq = torch.stack(tokens, dim=0)  # (T, B, D)
        cls = self.cls_token.expand(1, B, -1)
        seq = torch.cat([cls, seq], dim=0) + self.pos_emb
        out = self.encoder(seq)[0]  # (B, D)
        return torch.sigmoid(self.head(out))


class MSAPNet(nn.Module):
    """
    Proposed Multi-Scale Acoustic-Physiological Gated Attention Network (MS-APNet).
    - Dual-scale acoustic streams: Static Mean Stream (260) + Temporal Variability Stream (260)
    - Multi-head cross-stream self-attention over 4 psychoacoustic tokens per scale (8 acoustic tokens)
    - Optional physiological EDA stream with gated cross-modal fusion
    """
    def __init__(self, d_ac=520, d_eda=0, out_dim=2, d_model=128, dropout=0.3,
                 use_dual_scale=True, use_gated_fusion=True):
        super().__init__()
        self.d_ac = d_ac
        self.d_eda = d_eda
        self.use_dual_scale = use_dual_scale and (d_ac == 520)
        self.use_gated_fusion = use_gated_fusion

        if self.use_dual_scale:
            # Split 260 into 4 sub-bands (65 dims each) for each scale -> 8 tokens
            self.n_sub = 4
            self.sub_dim = 65
            self.mean_projs = nn.ModuleList([
                nn.Sequential(nn.Linear(self.sub_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
                for _ in range(self.n_sub)
            ])
            self.std_projs = nn.ModuleList([
                nn.Sequential(nn.Linear(self.sub_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
                for _ in range(self.n_sub)
            ])
            self.scale_emb = nn.Parameter(torch.randn(2, 1, d_model) * 0.02)
            self.attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout)
            self.norm1 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model)
            )
            self.norm2 = nn.LayerNorm(d_model)
            self.gate_scale = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
            self.ac_out_dim = d_model
        else:
            self.flat_enc = nn.Sequential(
                nn.Linear(d_ac, d_model * 2), nn.LayerNorm(d_model * 2), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model), nn.LayerNorm(d_model), nn.GELU()
            )
            self.ac_out_dim = d_model

        if d_eda > 0:
            self.eda_enc = nn.Sequential(
                nn.Linear(d_eda, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU()
            )
            if use_gated_fusion:
                self.modal_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
                head_in = d_model
            else:
                head_in = d_model * 2
        else:
            head_in = d_model

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, out_dim)
        )
        self.last_gate_weights = None

    def forward(self, x_ac, x_eda=None):
        if self.use_dual_scale:
            x_m = x_ac[:, :260]
            x_s = x_ac[:, 260:]
            tok_m = [self.mean_projs[i](x_m[:, i*65:(i+1)*65]) for i in range(4)]
            tok_s = [self.std_projs[i](x_s[:, i*65:(i+1)*65]) for i in range(4)]
            seq_m = torch.stack(tok_m, dim=0) + self.scale_emb[0]  # (4, B, D)
            seq_s = torch.stack(tok_s, dim=0) + self.scale_emb[1]  # (4, B, D)
            seq = torch.cat([seq_m, seq_s], dim=0)  # (8, B, D)
            attn_out, _ = self.attn(seq, seq, seq)
            seq = self.norm1(seq + attn_out)
            seq = self.norm2(seq + self.ffn(seq))
            h_m = seq[:4].mean(dim=0)
            h_s = seq[4:].mean(dim=0)
            if self.use_gated_fusion:
                g = self.gate_scale(torch.cat([h_m, h_s], dim=-1))
                h_ac = g * h_m + (1.0 - g) * h_s
            else:
                h_ac = 0.5 * (h_m + h_s)
        else:
            h_ac = self.flat_enc(x_ac)

        if self.d_eda > 0 and x_eda is not None:
            h_eda = self.eda_enc(x_eda)
            if self.use_gated_fusion:
                gm = self.modal_gate(torch.cat([h_ac, h_eda], dim=-1))
                self.last_gate_weights = gm.detach()
                h = gm * h_ac + (1.0 - gm) * h_eda
            else:
                h = torch.cat([h_ac, h_eda], dim=-1)
        else:
            h = h_ac

        return torch.sigmoid(self.head(h))


def train_torch_model(model, X_tr, Y_tr, X_va, Y_va, X_eda_tr=None, X_eda_va=None,
                      epochs=80, batch_size=64, lr=1e-3, weight_decay=1e-3, pcc_weight=0.25):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = JointVAPCCLoss(pcc_weight=pcc_weight)

    t_x = torch.tensor(X_tr, dtype=torch.float32)
    t_y = torch.tensor(Y_tr, dtype=torch.float32)
    if X_eda_tr is not None:
        t_e = torch.tensor(X_eda_tr, dtype=torch.float32)
        ds = TensorDataset(t_x, t_e, t_y)
    else:
        ds = TensorDataset(t_x, t_y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    best_loss = float("inf")
    best_state = None
    vx = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
    vy = torch.tensor(Y_va, dtype=torch.float32, device=DEVICE)
    ve = torch.tensor(X_eda_va, dtype=torch.float32, device=DEVICE) if X_eda_va is not None else None

    for ep in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad()
            if X_eda_tr is not None:
                bx, be, by = batch[0].to(DEVICE), batch[1].to(DEVICE), batch[2].to(DEVICE)
                pred = model(bx, be)
            else:
                bx, by = batch[0].to(DEVICE), batch[1].to(DEVICE)
                pred = model(bx)
            loss = crit(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vpred = model(vx, ve) if ve is not None else model(vx)
            vloss = float(F.mse_loss(vpred, vy).item())
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        preds = (model(vx, ve) if ve is not None else model(vx)).cpu().numpy()
    return model, preds


# ============================================================
# EXPERIMENT 1: Song-Level 5-Fold Benchmarking (DEAM & PMEmo)
# ============================================================
def run_song_level_benchmark(X_ac, Y, dataset_name, X_eda=None):
    print(f"\n[2/6] Running 5-fold Song-Independent Benchmark on {dataset_name} (N={len(X_ac)})...")
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    model_names = [
        "Ridge", "SVR (RBF)", "Random Forest", "XGBoost", "LightGBM",
        "ResMLP", "1D-CNN", "FT-Transformer", "MS-APNet (Acoustic)"
    ]
    if X_eda is not None:
        model_names += ["MS-APNet (EDA-Only)", "MS-APNet (Acoustic+EDA)"]

    oof_preds = {m: np.zeros_like(Y) for m in model_names}
    fold_res = {m: {"V": [], "A": []} for m in model_names}
    efficiency = {}

    for fold, (tr, va) in enumerate(kf.split(X_ac)):
        sc_ac = StandardScaler()
        Xtr = sc_ac.fit_transform(X_ac[tr])
        Xva = sc_ac.transform(X_ac[va])
        Ytr, Yva = Y[tr], Y[va]

        if X_eda is not None:
            sc_ed = StandardScaler()
            Etr = sc_ed.fit_transform(X_eda[tr])
            Eva = sc_ed.transform(X_eda[va])
        else:
            Etr, Eva = None, None

        # --- Classical ML (fit separate V and A) ---
        classical_defs = {
            "Ridge": lambda: Ridge(alpha=500.0),
            "SVR (RBF)": lambda: SVR(C=1.0, epsilon=0.02, kernel="rbf"),
            "Random Forest": lambda: RandomForestRegressor(n_estimators=200, max_depth=14, n_jobs=-1, random_state=SEED + fold),
            "XGBoost": lambda: xgb.XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5, random_state=SEED + fold, n_jobs=8, verbosity=0),
            "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=250, num_leaves=23, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5, random_state=SEED + fold, n_jobs=8, verbose=-1),
        }
        for name, ctor in classical_defs.items():
            preds = np.zeros_like(Yva)
            for d in range(2):
                clf = ctor()
                clf.fit(Xtr, Ytr[:, d])
                preds[:, d] = np.clip(clf.predict(Xva), 0.0, 1.0)
            oof_preds[name][va] = preds
            fold_res[name]["V"].append(eval_metrics(Yva[:, 0], preds[:, 0]))
            fold_res[name]["A"].append(eval_metrics(Yva[:, 1], preds[:, 1]))

        # --- Deep Neural Models ---
        set_seed(SEED + fold)
        dl_defs = {
            "ResMLP": lambda: ResidualMLP(Xtr.shape[1], out_dim=2, hidden=256, dropout=0.35),
            "1D-CNN": lambda: SpectralCNN1D(Xtr.shape[1], out_dim=2, dropout=0.30),
            "FT-Transformer": lambda: FTTransformerNet(Xtr.shape[1], out_dim=2, n_tokens=8, d_model=128, nhead=4, num_layers=2, dropout=0.25),
            "MS-APNet (Acoustic)": lambda: MSAPNet(d_ac=Xtr.shape[1], d_eda=0, out_dim=2, d_model=128, dropout=0.30),
        }
        for name, ctor in dl_defs.items():
            set_seed(SEED + fold)
            m_obj = ctor()
            m_obj, preds = train_torch_model(m_obj, Xtr, Ytr, Xva, Yva, epochs=85, batch_size=64, lr=1e-3, weight_decay=2e-3, pcc_weight=0.25)
            oof_preds[name][va] = preds
            fold_res[name]["V"].append(eval_metrics(Yva[:, 0], preds[:, 0]))
            fold_res[name]["A"].append(eval_metrics(Yva[:, 1], preds[:, 1]))
            if fold == 0:
                sample = (torch.randn(1, Xtr.shape[1], device=DEVICE),)
                efficiency[name] = {"params": count_params(m_obj), "latency_ms": measure_latency_ms(m_obj, sample)}

        if X_eda is not None:
            # EDA-Only
            set_seed(SEED + fold)
            m_eda = ResidualMLP(Etr.shape[1], out_dim=2, hidden=64, dropout=0.25)
            m_eda, preds_eda = train_torch_model(m_eda, Etr, Ytr, Eva, Yva, epochs=80, batch_size=64, lr=2e-3, weight_decay=1e-3, pcc_weight=0.25)
            oof_preds["MS-APNet (EDA-Only)"][va] = preds_eda
            fold_res["MS-APNet (EDA-Only)"]["V"].append(eval_metrics(Yva[:, 0], preds_eda[:, 0]))
            fold_res["MS-APNet (EDA-Only)"]["A"].append(eval_metrics(Yva[:, 1], preds_eda[:, 1]))

            # Acoustic + EDA Gated Fusion
            set_seed(SEED + fold)
            m_mm = MSAPNet(d_ac=Xtr.shape[1], d_eda=Etr.shape[1], out_dim=2, d_model=128, dropout=0.30)
            m_mm, preds_mm = train_torch_model(m_mm, Xtr, Ytr, Xva, Yva, X_eda_tr=Etr, X_eda_va=Eva, epochs=85, batch_size=64, lr=1e-3, weight_decay=2e-3, pcc_weight=0.25)
            oof_preds["MS-APNet (Acoustic+EDA)"][va] = preds_mm
            fold_res["MS-APNet (Acoustic+EDA)"]["V"].append(eval_metrics(Yva[:, 0], preds_mm[:, 0]))
            fold_res["MS-APNet (Acoustic+EDA)"]["A"].append(eval_metrics(Yva[:, 1], preds_mm[:, 1]))
            if fold == 0:
                sample = (torch.randn(1, Xtr.shape[1], device=DEVICE), torch.randn(1, Etr.shape[1], device=DEVICE))
                efficiency["MS-APNet (Acoustic+EDA)"] = {"params": count_params(m_mm), "latency_ms": measure_latency_ms(m_mm, sample)}

        print(f"   Fold {fold+1}/5 done on {dataset_name}")

    # Summarize & run statistical significance tests against best proposed model
    ref_model = "MS-APNet (Acoustic+EDA)" if X_eda is not None else "MS-APNet (Acoustic)"
    summary = {}
    stat_tests = {}
    for m in model_names:
        summary[m] = {
            "Valence": summarize_folds(fold_res[m]["V"]),
            "Arousal": summarize_folds(fold_res[m]["A"]),
        }
        if m != ref_model:
            stat_tests[m] = {}
            for dim_idx, dim_name in enumerate(["Valence", "Arousal"]):
                err_ref = np.abs(Y[:, dim_idx] - oof_preds[ref_model][:, dim_idx])
                err_cmp = np.abs(Y[:, dim_idx] - oof_preds[m][:, dim_idx])
                t_stat, p_t = stats.ttest_rel(err_ref, err_cmp)
                w_stat, p_w = stats.wilcoxon(err_ref, err_cmp)
                stat_tests[m][dim_name] = {
                    "mean_abs_err_diff": float(np.mean(err_cmp - err_ref)),
                    "t_stat": float(t_stat), "p_ttest": float(p_t),
                    "w_stat": float(w_stat), "p_wilcoxon": float(p_w),
                }

    print(f"   --- {dataset_name} Summary (R2 / PCC / RMSE) ---")
    for m in model_names:
        v = summary[m]["Valence"]
        a = summary[m]["Arousal"]
        print(f"   {m:24s} | V: R2={v['R2']['mean']:.3f}+/-{v['R2']['std']:.3f}, PCC={v['PCC']['mean']:.3f}, RMSE={v['RMSE']['mean']:.4f} | A: R2={a['R2']['mean']:.3f}+/-{a['R2']['std']:.3f}, PCC={a['PCC']['mean']:.3f}, RMSE={a['RMSE']['mean']:.4f}")

    return summary, stat_tests, oof_preds, efficiency


deam_summary, deam_stats, deam_oof, deam_eff = run_song_level_benchmark(X_deam, Y_deam, "DEAM", X_eda=None)
pmemo_summary, pmemo_stats, pmemo_oof, pmemo_eff = run_song_level_benchmark(X_pmemo_ac, Y_pmemo, "PMEmo", X_eda=X_pmemo_eda)


# ============================================================
# EXPERIMENT 2: Dynamic Continuous MER on PMEmo (2 Hz sequences)
# ============================================================
print("\n[3/6] Running Dynamic Continuous Emotion Tracking on PMEmo (N=761 songs, 0.5s frames)...")
npz = np.load(PMEMO_NPZ, allow_pickle=True)
D_ac = npz["X_ac"].astype(np.float32)       # (761, 146, 260)
D_eda = npz["X_eda"].astype(np.float32)     # (761, 146, 5)
D_va = npz["Y_va"].astype(np.float32)       # (761, 146, 2)
D_lens = npz["lengths"].astype(np.int64)    # (761,)
D_ac = np.nan_to_num(D_ac, nan=0.0, posinf=0.0, neginf=0.0)
D_eda = np.nan_to_num(D_eda, nan=0.0, posinf=0.0, neginf=0.0)


class DynModel(nn.Module):
    def __init__(self, arch, d_ac=260, d_eda=5, hidden=128, dropout=0.25):
        super().__init__()
        self.arch = arch
        if arch == "Temporal-CNN":
            self.net = nn.Sequential(
                nn.Conv1d(d_ac, hidden, kernel_size=5, padding=2), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(hidden, hidden, kernel_size=3, padding=1), nn.BatchNorm1d(hidden), nn.GELU(),
            )
            self.head = nn.Linear(hidden, 2)
        elif arch == "BiGRU":
            self.in_proj = nn.Sequential(nn.Linear(d_ac, hidden), nn.LayerNorm(hidden), nn.GELU())
            self.rnn = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
            self.head = nn.Linear(hidden, 2)
        elif arch == "CRNN":
            self.conv = nn.Sequential(
                nn.Conv1d(d_ac, hidden, kernel_size=5, padding=2), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout)
            )
            self.rnn = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
            self.head = nn.Linear(hidden, 2)
        elif arch == "Temporal-Transformer":
            self.in_proj = nn.Sequential(nn.Linear(d_ac, hidden), nn.LayerNorm(hidden), nn.GELU())
            enc = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=hidden * 2, dropout=dropout, activation="gelu")
            self.trans = nn.TransformerEncoder(enc, num_layers=2)
            self.head = nn.Linear(hidden, 2)
        elif arch in ("MS-APNet-Dyn (Acoustic)", "MS-APNet-Dyn (Acoustic+EDA)"):
            # Multi-scale dilated conv (k=3, k=7, dilated k=5) + BiGRU + optional EDA gated fusion
            self.b1 = nn.Conv1d(d_ac, hidden // 2, kernel_size=3, padding=1)
            self.b2 = nn.Conv1d(d_ac, hidden // 2, kernel_size=7, padding=3)
            self.b3 = nn.Conv1d(d_ac, hidden // 2, kernel_size=5, padding=4, dilation=2)
            self.fuse_c = nn.Sequential(nn.Conv1d((hidden // 2) * 3, hidden, kernel_size=1), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout))
            self.rnn = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
            self.use_eda = (arch == "MS-APNet-Dyn (Acoustic+EDA)")
            if self.use_eda:
                self.eda_conv = nn.Sequential(
                    nn.Conv1d(d_eda, hidden // 2, kernel_size=5, padding=2), nn.BatchNorm1d(hidden // 2), nn.GELU(),
                    nn.Conv1d(hidden // 2, hidden, kernel_size=3, padding=1), nn.BatchNorm1d(hidden), nn.GELU()
                )
                self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
            self.norm = nn.LayerNorm(hidden)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, x_ac, x_eda=None):
        if self.arch == "Temporal-CNN":
            h = self.net(x_ac.transpose(1, 2)).transpose(1, 2)
        elif self.arch == "BiGRU":
            h, _ = self.rnn(self.in_proj(x_ac))
        elif self.arch == "CRNN":
            c = self.conv(x_ac.transpose(1, 2)).transpose(1, 2)
            h, _ = self.rnn(c)
        elif self.arch == "Temporal-Transformer":
            h = self.in_proj(x_ac).transpose(0, 1)  # (T, B, D)
            h = self.trans(h).transpose(0, 1)
        else:
            xt = x_ac.transpose(1, 2)
            c = torch.cat([F.gelu(self.b1(xt)), F.gelu(self.b2(xt)), F.gelu(self.b3(xt))], dim=1)
            c = self.fuse_c(c).transpose(1, 2)
            h, _ = self.rnn(c)
            if self.use_eda and x_eda is not None:
                he = self.eda_conv(x_eda.transpose(1, 2)).transpose(1, 2)
                g = self.gate(torch.cat([h, he], dim=-1))
                h = self.norm(g * h + (1.0 - g) * he)
            else:
                h = self.norm(h)
        return torch.sigmoid(self.head(h))


def run_dynamic_benchmark():
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    archs = ["Temporal-CNN", "BiGRU", "CRNN", "Temporal-Transformer", "MS-APNet-Dyn (Acoustic)", "MS-APNet-Dyn (Acoustic+EDA)"]
    fold_res = {a: {"V": [], "A": []} for a in archs}
    dyn_eff = {}
    sample_trajs = None

    for fold, (tr, va) in enumerate(kf.split(D_ac)):
        # Fit frame scaler strictly on valid frames of training songs
        tr_frames = np.concatenate([D_ac[i, :D_lens[i]] for i in tr], axis=0)
        mu_ac, sd_ac = tr_frames.mean(axis=0), tr_frames.std(axis=0) + 1e-6
        tr_ef = np.concatenate([D_eda[i, :D_lens[i]] for i in tr], axis=0)
        mu_ed, sd_ed = tr_ef.mean(axis=0), tr_ef.std(axis=0) + 1e-6

        Xtr = (D_ac[tr] - mu_ac) / sd_ac
        Xva = (D_ac[va] - mu_ac) / sd_ac
        Etr = (D_eda[tr] - mu_ed) / sd_ed
        Eva = (D_eda[va] - mu_ed) / sd_ed
        Ytr, Yva = D_va[tr], D_va[va]
        Ltr, Lva = D_lens[tr], D_lens[va]

        # Build masks
        max_T = D_ac.shape[1]
        Mtr = (np.arange(max_T)[None, :] < Ltr[:, None]).astype(np.float32)
        Mva = (np.arange(max_T)[None, :] < Lva[:, None]).astype(np.float32)

        for arch in archs:
            set_seed(SEED + fold)
            model = DynModel(arch, d_ac=260, d_eda=5, hidden=128, dropout=0.25).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)

            ds = TensorDataset(
                torch.tensor(Xtr, dtype=torch.float32),
                torch.tensor(Etr, dtype=torch.float32),
                torch.tensor(Ytr, dtype=torch.float32),
                torch.tensor(Mtr, dtype=torch.float32),
            )
            loader = DataLoader(ds, batch_size=32, shuffle=True)

            vx = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
            ve = torch.tensor(Eva, dtype=torch.float32, device=DEVICE)
            vy = torch.tensor(Yva, dtype=torch.float32, device=DEVICE)
            vm = torch.tensor(Mva, dtype=torch.float32, device=DEVICE)

            best_loss = float("inf")
            best_pred = None
            for ep in range(50):
                model.train()
                for bx, be, by, bm in loader:
                    bx, be, by, bm = bx.to(DEVICE), be.to(DEVICE), by.to(DEVICE), bm.to(DEVICE)
                    opt.zero_grad()
                    pred = model(bx, be)
                    m_exp = bm.unsqueeze(-1)
                    diff = F.smooth_l1_loss(pred, by, reduction="none", beta=0.1) * m_exp
                    loss = diff.sum() / (m_exp.sum() * 2.0 + 1e-8)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    vp = model(vx, ve)
                    m_exp = vm.unsqueeze(-1)
                    vloss = float((((vp - vy) ** 2) * m_exp).sum().item() / (m_exp.sum().item() * 2.0 + 1e-8))
                    if vloss < best_loss:
                        best_loss = vloss
                        best_pred = vp.cpu().numpy()

            # Flatten valid frames
            y_v_true, y_v_pred, y_a_true, y_a_pred = [], [], [], []
            for idx_i, L in enumerate(Lva):
                y_v_true.append(Yva[idx_i, :L, 0])
                y_v_pred.append(best_pred[idx_i, :L, 0])
                y_a_true.append(Yva[idx_i, :L, 1])
                y_a_pred.append(best_pred[idx_i, :L, 1])
            fold_res[arch]["V"].append(eval_metrics(np.concatenate(y_v_true), np.concatenate(y_v_pred)))
            fold_res[arch]["A"].append(eval_metrics(np.concatenate(y_a_true), np.concatenate(y_a_pred)))

            if fold == 0:
                dyn_eff[arch] = {
                    "params": count_params(model),
                    "latency_ms": measure_latency_ms(model, (torch.randn(1, 60, 260, device=DEVICE), torch.randn(1, 60, 5, device=DEVICE))),
                }
                if arch == "MS-APNet-Dyn (Acoustic+EDA)":
                    # Save 3 representative song trajectories for visualization
                    pick = [int(np.argmax(Lva)), 0, 1]
                    sample_trajs = []
                    for pi in pick:
                        L = int(Lva[pi])
                        sample_trajs.append({
                            "song_id": int(npz["song_ids"][va[pi]]),
                            "length": L,
                            "v_true": Yva[pi, :L, 0].tolist(),
                            "v_pred": best_pred[pi, :L, 0].tolist(),
                            "a_true": Yva[pi, :L, 1].tolist(),
                            "a_pred": best_pred[pi, :L, 1].tolist(),
                            "eda_mean": D_eda[va[pi], :L, 0].tolist(),
                        })

        print(f"   Dynamic Fold {fold+1}/5 done")

    dyn_summary = {a: {"Valence": summarize_folds(fold_res[a]["V"]), "Arousal": summarize_folds(fold_res[a]["A"])} for a in archs}
    for a in archs:
        v, ar = dyn_summary[a]["Valence"], dyn_summary[a]["Arousal"]
        print(f"   {a:28s} | V: R2={v['R2']['mean']:.3f}, PCC={v['PCC']['mean']:.3f}, RMSE={v['RMSE']['mean']:.4f} | A: R2={ar['R2']['mean']:.3f}, PCC={ar['PCC']['mean']:.3f}, RMSE={ar['RMSE']['mean']:.4f}")
    return dyn_summary, dyn_eff, sample_trajs


dyn_summary, dyn_eff, sample_trajs = run_dynamic_benchmark()


# ============================================================
# EXPERIMENT 3: Cross-Corpus Generalization (DEAM <-> PMEmo)
# ============================================================
print("\n[4/6] Running Cross-Corpus Generalization (Zero-Shot, Domain-Aligned, Few-Shot Fine-Tuning)...")
def run_cross_corpus(X_src, Y_src, X_tgt, Y_tgt, direction_name):
    res = {}
    # 1. Raw Zero-Shot (source scaler applied directly to target)
    sc_src = StandardScaler()
    Xs_s = sc_src.fit_transform(X_src)
    Xt_raw = sc_src.transform(X_tgt)

    # 2. Unsupervised Domain-Aligned Zero-Shot (per-corpus Z-score alignment)
    sc_tgt = StandardScaler()
    Xt_aligned = sc_tgt.fit_transform(X_tgt)

    # Train MS-APNet and LightGBM on full source
    set_seed(SEED)
    # 90/10 split of source for early stopping
    n_s = len(Xs_s)
    perm = np.random.RandomState(SEED).permutation(n_s)
    tr_i, va_i = perm[:int(0.88 * n_s)], perm[int(0.88 * n_s):]

    ms_src = MSAPNet(d_ac=520, d_eda=0, out_dim=2, d_model=128, dropout=0.30)
    ms_src, _ = train_torch_model(ms_src, Xs_s[tr_i], Y_src[tr_i], Xs_s[va_i], Y_src[va_i], epochs=85, batch_size=64, lr=1e-3, weight_decay=2e-3, pcc_weight=0.25)

    ms_src.eval()
    with torch.no_grad():
        pred_raw = ms_src(torch.tensor(Xt_raw, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        pred_aln = ms_src(torch.tensor(Xt_aligned, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    res["Zero-Shot (Raw)"] = {
        "Valence": eval_metrics(Y_tgt[:, 0], pred_raw[:, 0]),
        "Arousal": eval_metrics(Y_tgt[:, 1], pred_raw[:, 1]),
    }
    res["Zero-Shot (Domain-Aligned)"] = {
        "Valence": eval_metrics(Y_tgt[:, 0], pred_aln[:, 0]),
        "Arousal": eval_metrics(Y_tgt[:, 1], pred_aln[:, 1]),
    }

    # LightGBM Zero-Shot (Domain-Aligned) for comparison
    lgb_pred = np.zeros_like(Y_tgt)
    for d in range(2):
        clf = lgb.LGBMRegressor(n_estimators=250, num_leaves=23, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5, random_state=SEED, n_jobs=8, verbose=-1)
        clf.fit(Xs_s, Y_src[:, d])
        lgb_pred[:, d] = np.clip(clf.predict(Xt_aligned), 0.0, 1.0)
    res["LightGBM Zero-Shot (Aligned)"] = {
        "Valence": eval_metrics(Y_tgt[:, 0], lgb_pred[:, 0]),
        "Arousal": eval_metrics(Y_tgt[:, 1], lgb_pred[:, 1]),
    }

    # 3. Few-Shot Fine-Tuning vs. From-Scratch (10%, 25%, 50% target labels, evaluated on held-out 50% target)
    rng = np.random.RandomState(SEED)
    t_perm = rng.permutation(len(X_tgt))
    eval_idx = t_perm[int(0.5 * len(X_tgt)):]
    pool_idx = t_perm[:int(0.5 * len(X_tgt))]
    src_state = {k: v.cpu().clone() for k, v in ms_src.state_dict().items()}

    for frac in [0.10, 0.25, 0.50]:
        k_n = max(20, int(frac * len(X_tgt)))
        ft_idx = pool_idx[:min(k_n, len(pool_idx))]
        sc_ft = StandardScaler()
        X_ft = sc_ft.fit_transform(X_tgt[ft_idx])
        X_ev = sc_ft.transform(X_tgt[eval_idx])
        Y_ft, Y_ev = Y_tgt[ft_idx], Y_tgt[eval_idx]

        # Fine-tuned from source
        set_seed(SEED)
        m_ft = MSAPNet(d_ac=520, d_eda=0, out_dim=2, d_model=128, dropout=0.30)
        m_ft.load_state_dict(src_state)
        m_ft, p_ft = train_torch_model(m_ft, X_ft, Y_ft, X_ev, Y_ev, epochs=45, batch_size=32, lr=5e-4, weight_decay=2e-3, pcc_weight=0.25)

        # Trained from scratch on same few-shot subset
        set_seed(SEED)
        m_sc = MSAPNet(d_ac=520, d_eda=0, out_dim=2, d_model=128, dropout=0.30)
        m_sc, p_sc = train_torch_model(m_sc, X_ft, Y_ft, X_ev, Y_ev, epochs=60, batch_size=32, lr=1e-3, weight_decay=2e-3, pcc_weight=0.25)

        key_ft = f"Fine-Tuned ({int(frac*100)}%)"
        key_sc = f"From-Scratch ({int(frac*100)}%)"
        res[key_ft] = {"Valence": eval_metrics(Y_ev[:, 0], p_ft[:, 0]), "Arousal": eval_metrics(Y_ev[:, 1], p_ft[:, 1])}
        res[key_sc] = {"Valence": eval_metrics(Y_ev[:, 0], p_sc[:, 0]), "Arousal": eval_metrics(Y_ev[:, 1], p_sc[:, 1])}

    print(f"   --- Cross-Corpus {direction_name} ---")
    for k, v in res.items():
        print(f"   {k:28s} | V: R2={v['Valence']['R2']:.3f}, PCC={v['Valence']['PCC']:.3f}, RMSE={v['Valence']['RMSE']:.4f} | A: R2={v['Arousal']['R2']:.3f}, PCC={v['Arousal']['PCC']:.3f}, RMSE={v['Arousal']['RMSE']:.4f}")
    return res


cross_deam_to_pmemo = run_cross_corpus(X_deam, Y_deam, X_pmemo_ac, Y_pmemo, "DEAM -> PMEmo")
cross_pmemo_to_deam = run_cross_corpus(X_pmemo_ac, Y_pmemo, X_deam, Y_deam, "PMEmo -> DEAM")


# ============================================================
# EXPERIMENT 4: Ablation Study (5-fold CV on DEAM & PMEmo)
# ============================================================
print("\n[5/6] Running Systematic Ablation Study on DEAM and PMEmo...")
def run_ablation(X_ac, Y, dataset_name, X_eda=None):
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    variants = [
        ("Full MS-APNet", dict(use_dual_scale=True, use_gated_fusion=True, pcc_weight=0.25, multi_task=True, use_eda=(X_eda is not None))),
        ("w/o Dual-Scale Stream", dict(use_dual_scale=False, use_gated_fusion=True, pcc_weight=0.25, multi_task=True, use_eda=(X_eda is not None))),
        ("w/o Gated Fusion", dict(use_dual_scale=True, use_gated_fusion=False, pcc_weight=0.25, multi_task=True, use_eda=(X_eda is not None))),
        ("w/o PCC Loss", dict(use_dual_scale=True, use_gated_fusion=True, pcc_weight=0.0, multi_task=True, use_eda=(X_eda is not None))),
        ("w/o Multi-Task VA", dict(use_dual_scale=True, use_gated_fusion=True, pcc_weight=0.25, multi_task=False, use_eda=(X_eda is not None))),
    ]
    if X_eda is not None:
        variants.append(("w/o EDA Modality", dict(use_dual_scale=True, use_gated_fusion=True, pcc_weight=0.25, multi_task=True, use_eda=False)))

    fold_res = {v[0]: {"V": [], "A": []} for v in variants}
    for fold, (tr, va) in enumerate(kf.split(X_ac)):
        sc_ac = StandardScaler()
        Xtr, Xva = sc_ac.fit_transform(X_ac[tr]), sc_ac.transform(X_ac[va])
        Ytr, Yva = Y[tr], Y[va]
        if X_eda is not None:
            sc_ed = StandardScaler()
            Etr, Eva = sc_ed.fit_transform(X_eda[tr]), sc_ed.transform(X_eda[va])
        else:
            Etr, Eva = None, None

        for vname, cfg in variants:
            set_seed(SEED + fold)
            d_ed = Etr.shape[1] if (cfg["use_eda"] and Etr is not None) else 0
            e_tr = Etr if d_ed > 0 else None
            e_va = Eva if d_ed > 0 else None

            if cfg["multi_task"]:
                m = MSAPNet(d_ac=Xtr.shape[1], d_eda=d_ed, out_dim=2, d_model=128, dropout=0.30,
                            use_dual_scale=cfg["use_dual_scale"], use_gated_fusion=cfg["use_gated_fusion"])
                _, preds = train_torch_model(m, Xtr, Ytr, Xva, Yva, X_eda_tr=e_tr, X_eda_va=e_va,
                                             epochs=85, batch_size=64, lr=1e-3, weight_decay=2e-3, pcc_weight=cfg["pcc_weight"])
            else:
                preds = np.zeros_like(Yva)
                for d in range(2):
                    set_seed(SEED + fold + d * 100)
                    m = MSAPNet(d_ac=Xtr.shape[1], d_eda=d_ed, out_dim=1, d_model=128, dropout=0.30,
                                use_dual_scale=cfg["use_dual_scale"], use_gated_fusion=cfg["use_gated_fusion"])
                    _, pd1 = train_torch_model(m, Xtr, Ytr[:, d:d+1], Xva, Yva[:, d:d+1], X_eda_tr=e_tr, X_eda_va=e_va,
                                               epochs=85, batch_size=64, lr=1e-3, weight_decay=2e-3, pcc_weight=cfg["pcc_weight"])
                    preds[:, d] = pd1[:, 0]

            fold_res[vname]["V"].append(eval_metrics(Yva[:, 0], preds[:, 0]))
            fold_res[vname]["A"].append(eval_metrics(Yva[:, 1], preds[:, 1]))

    ab_sum = {v[0]: {"Valence": summarize_folds(fold_res[v[0]]["V"]), "Arousal": summarize_folds(fold_res[v[0]]["A"])} for v in variants}
    print(f"   --- Ablation on {dataset_name} ---")
    for vname, _ in variants:
        v, a = ab_sum[vname]["Valence"], ab_sum[vname]["Arousal"]
        print(f"   {vname:24s} | V: R2={v['R2']['mean']:.3f}, PCC={v['PCC']['mean']:.3f}, RMSE={v['RMSE']['mean']:.4f} | A: R2={a['R2']['mean']:.3f}, PCC={a['PCC']['mean']:.3f}, RMSE={a['RMSE']['mean']:.4f}")
    return ab_sum


ablation_deam = run_ablation(X_deam, Y_deam, "DEAM", X_eda=None)
ablation_pmemo = run_ablation(X_pmemo_ac, Y_pmemo, "PMEmo", X_eda=X_pmemo_eda)


# ============================================================
# EXPERIMENT 5: Explainability (SHAP + Feature Family Contribution)
# ============================================================
print("\n[6/6] Computing SHAP Explainability & Psychoacoustic/Physiological Feature Importance...")
def compute_shap_summary(X, Y, col_names):
    out = {}
    for d, dname in enumerate(["Valence", "Arousal"]):
        clf = lgb.LGBMRegressor(n_estimators=250, num_leaves=23, learning_rate=0.04, subsample=0.8, colsample_bytree=0.5, random_state=SEED, n_jobs=8, verbose=-1)
        clf.fit(X, Y[:, d])
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X)
        mean_abs = np.mean(np.abs(sv), axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:15]
        top_feats = [{"feature": col_names[i], "mean_abs_shap": float(mean_abs[i]), "family": feature_family(col_names[i])} for i in top_idx]
        # Aggregate by family
        fam_totals = {}
        for i, cname in enumerate(col_names):
            fam = feature_family(cname)
            fam_totals[fam] = fam_totals.get(fam, 0.0) + float(mean_abs[i])
        tot = sum(fam_totals.values()) + 1e-12
        fam_pct = {k: float(v / tot * 100.0) for k, v in fam_totals.items()}
        out[dname] = {"top_features": top_feats, "family_pct": fam_pct}
    return out


shap_deam = compute_shap_summary(X_deam, Y_deam, ordered_520)
X_pmemo_full = np.concatenate([X_pmemo_ac, X_pmemo_eda], axis=1)
shap_pmemo = compute_shap_summary(X_pmemo_full, Y_pmemo, ordered_520 + eda_cols)

print("   DEAM Family % (Arousal):", shap_deam["Arousal"]["family_pct"])
print("   PMEmo Family % (Arousal):", shap_pmemo["Arousal"]["family_pct"])

# Save all results
all_results = {
    "dataset_info": {
        "DEAM": {"n_songs": int(len(X_deam)), "n_acoustic_features": 520, "v_mean": float(Y_deam[:,0].mean()), "v_std": float(Y_deam[:,0].std()), "a_mean": float(Y_deam[:,1].mean()), "a_std": float(Y_deam[:,1].std())},
        "PMEmo": {"n_songs": int(len(X_pmemo_ac)), "n_dynamic_songs": int(len(D_ac)), "n_acoustic_features": 520, "n_eda_features": int(len(eda_cols)), "v_mean": float(Y_pmemo[:,0].mean()), "v_std": float(Y_pmemo[:,0].std()), "a_mean": float(Y_pmemo[:,1].mean()), "a_std": float(Y_pmemo[:,1].std())},
    },
    "song_level_deam": deam_summary,
    "song_level_deam_stats": deam_stats,
    "song_level_pmemo": pmemo_summary,
    "song_level_pmemo_stats": pmemo_stats,
    "efficiency_song_level": {**deam_eff, **pmemo_eff},
    "dynamic_pmemo": dyn_summary,
    "efficiency_dynamic": dyn_eff,
    "cross_corpus_deam_to_pmemo": cross_deam_to_pmemo,
    "cross_corpus_pmemo_to_deam": cross_pmemo_to_deam,
    "ablation_deam": ablation_deam,
    "ablation_pmemo": ablation_pmemo,
    "shap_deam": shap_deam,
    "shap_pmemo": shap_pmemo,
    "sample_dynamic_trajectories": sample_trajs,
}

with open(os.path.join(RES_DIR, "all_experiment_results.json"), "w") as f:
    json.dump(all_results, f, indent=2)

# Save OOF predictions for scatter / residual / error analysis plots
np.savez_compressed(
    os.path.join(RES_DIR, "oof_predictions.npz"),
    Y_deam=Y_deam,
    Y_pmemo=Y_pmemo,
    deam_msap=deam_oof["MS-APNet (Acoustic)"],
    deam_lgb=deam_oof["LightGBM"],
    deam_ft=deam_oof["FT-Transformer"],
    pmemo_msap_mm=pmemo_oof["MS-APNet (Acoustic+EDA)"],
    pmemo_msap_ac=pmemo_oof["MS-APNet (Acoustic)"],
    pmemo_lgb=pmemo_oof["LightGBM"],
    pmemo_eda_only=pmemo_oof["MS-APNet (EDA-Only)"],
)
print(f"\nALL EXPERIMENTS COMPLETED SUCCESSFULLY! Saved to {RES_DIR}")
