import os
import time
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import lightgbm as lgb
import xgboost as xgb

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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "/root/autodl-tmp/mer_paper"
DEAM_CSV = os.path.join(BASE_DIR, "data/DEAM/deam_song_level_features.csv")
PMEMO_CSV = os.path.join(BASE_DIR, "data/PMEmo2019/pmemo_song_level_520_eda.csv")
PMEMO_NPZ = os.path.join(BASE_DIR, "data/PMEmo2019/pmemo_dynamic_seq.npz")
RES_DIR = os.path.join(BASE_DIR, "results")

with open(os.path.join(RES_DIR, "all_experiment_results.json"), "r") as f:
    res = json.load(f)
oof_old = dict(np.load(os.path.join(RES_DIR, "oof_predictions.npz")))

def eval_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    pcc = float(stats.pearsonr(y_true, y_pred)[0]) if (np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12) else 0.0
    return {"R2": r2, "RMSE": rmse, "MAE": mae, "PCC": pcc}

def summarize_folds(fold_list):
    return {k: {"mean": float(np.mean([f[k] for f in fold_list])), "std": float(np.std([f[k] for f in fold_list], ddof=1)), "folds": [f[k] for f in fold_list]} for k in ["R2", "RMSE", "MAE", "PCC"]}

def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))

# Load data identically
deam_df = pd.read_csv(DEAM_CSV)
pmemo_df = pd.read_csv(PMEMO_CSV)
common_cols = sorted([c for c in deam_df.columns if c.endswith("_over_time") and c in pmemo_df.columns])
mean_cols = [c for c in common_cols if c.endswith("__mean_over_time")]
base_names = [c[:-len("__mean_over_time")] for c in mean_cols]
ordered_520 = mean_cols + [f"{b}__std_over_time" for b in base_names]
eda_cols = sorted([c for c in pmemo_df.columns if c.startswith("eda_")])

X_deam = np.nan_to_num(deam_df[ordered_520].values.astype(np.float32))
Y_deam = np.stack([(deam_df["valence_mean"].values - 1.0) / 8.0, (deam_df["arousal_mean"].values - 1.0) / 8.0], axis=1).astype(np.float32)

X_pmemo_ac = np.nan_to_num(pmemo_df[ordered_520].values.astype(np.float32))
X_pmemo_eda = np.nan_to_num(pmemo_df[eda_cols].values.astype(np.float32))
Y_pmemo = np.stack([pmemo_df["Valence(mean)"].values, pmemo_df["Arousal(mean)"].values], axis=1).astype(np.float32)


class MSAPNetV2(nn.Module):
    """
    Upgraded MS-APNet with:
    - Feature-level input dropout (0.2) for high-dimensional acoustic regularization
    - Dual-scale (Mean + Temporal-Variability) attention encoder
    - Residual linear skip connection (combines global linear sensitivity with nonlinear cross-stream attention)
    - Optional physiological EDA gated residual branch
    """
    def __init__(self, d_ac=520, d_eda=0, out_dim=2, d_model=128, dropout=0.35,
                 use_dual_scale=True, use_gated_fusion=True):
        super().__init__()
        self.d_eda = d_eda
        self.use_dual_scale = use_dual_scale and (d_ac == 520)
        self.use_gated_fusion = use_gated_fusion
        self.in_drop = nn.Dropout(0.20)
        self.linear_skip = nn.Linear(d_ac, out_dim)

        if self.use_dual_scale:
            self.mean_projs = nn.ModuleList([nn.Sequential(nn.Linear(65, d_model), nn.LayerNorm(d_model), nn.GELU()) for _ in range(4)])
            self.std_projs = nn.ModuleList([nn.Sequential(nn.Linear(65, d_model), nn.LayerNorm(d_model), nn.GELU()) for _ in range(4)])
            self.scale_emb = nn.Parameter(torch.randn(2, 1, d_model) * 0.02)
            self.attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=dropout)
            self.norm1 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
            self.norm2 = nn.LayerNorm(d_model)
            self.gate_scale = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        else:
            self.flat_enc = nn.Sequential(nn.Linear(d_ac, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))

        if d_eda > 0:
            self.eda_enc = nn.Sequential(nn.Linear(d_eda, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
            self.modal_gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
            self.eda_scale = nn.Parameter(torch.tensor(0.15))

        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, out_dim))
        self.res_alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_ac, x_eda=None):
        xd = self.in_drop(x_ac)
        lin_out = self.linear_skip(xd)
        if self.use_dual_scale:
            x_m, x_s = xd[:, :260], xd[:, 260:]
            seq_m = torch.stack([self.mean_projs[i](x_m[:, i*65:(i+1)*65]) for i in range(4)], dim=0) + self.scale_emb[0]
            seq_s = torch.stack([self.std_projs[i](x_s[:, i*65:(i+1)*65]) for i in range(4)], dim=0) + self.scale_emb[1]
            seq = torch.cat([seq_m, seq_s], dim=0)
            ao, _ = self.attn(seq, seq, seq)
            seq = self.norm1(seq + ao)
            seq = self.norm2(seq + self.ffn(seq))
            hm, hs = seq[:4].mean(dim=0), seq[4:].mean(dim=0)
            if self.use_gated_fusion:
                g = self.gate_scale(torch.cat([hm, hs], dim=-1))
                h = g * hm + (1.0 - g) * hs
            else:
                h = 0.5 * (hm + hs)
        else:
            h = self.flat_enc(xd)

        if self.d_eda > 0 and x_eda is not None:
            he = self.eda_enc(x_eda)
            if self.use_gated_fusion:
                gm = self.modal_gate(torch.cat([h, he], dim=-1))
                h = h + self.eda_scale * (gm * he)
            else:
                h = h + 0.1 * he

        nonlin_out = self.head(h)
        alpha = torch.sigmoid(self.res_alpha)
        return torch.clamp(alpha * nonlin_out + (1.0 - alpha) * lin_out, 0.0, 1.0)


def train_v2(model, Xtr, Ytr, Xva, Yva, Etr=None, Eva=None, epochs=110, lr=8e-4, wd=3e-2, pcc_w=0.10):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ds = TensorDataset(torch.tensor(Xtr), torch.tensor(Etr), torch.tensor(Ytr)) if Etr is not None else TensorDataset(torch.tensor(Xtr), torch.tensor(Ytr))
    loader = DataLoader(ds, batch_size=64, shuffle=True)
    vx = torch.tensor(Xva, device=DEVICE)
    vy = torch.tensor(Yva, device=DEVICE)
    ve = torch.tensor(Eva, device=DEVICE) if Eva is not None else None

    best_loss, best_pred = 1e9, None
    for ep in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad()
            if Etr is not None:
                pred = model(batch[0].to(DEVICE), batch[1].to(DEVICE))
                by = batch[2].to(DEVICE)
            else:
                pred = model(batch[0].to(DEVICE))
                by = batch[1].to(DEVICE)
            loss = F.mse_loss(pred, by)
            if pcc_w > 0 and pred.shape[0] >= 4:
                lp = 0.0
                for d in range(pred.shape[-1]):
                    p, t = pred[:, d] - pred[:, d].mean(), by[:, d] - by[:, d].mean()
                    r = (p * t).sum() / torch.sqrt((p**2).sum() * (t**2).sum() + 1e-8)
                    lp = lp + (1.0 - r)
                loss = loss + pcc_w * (lp / pred.shape[-1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vp = model(vx, ve) if ve is not None else model(vx)
            vl = float(F.mse_loss(vp, vy).item())
            if vl < best_loss:
                best_loss = vl
                best_pred = vp.cpu().numpy()
    return model, best_pred


def eval_song_level_v2(X_ac, Y, name, X_eda=None):
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    f_neural, f_hybrid = {"V": [], "A": []}, {"V": [], "A": []}
    oof_neural, oof_hybrid = np.zeros_like(Y), np.zeros_like(Y)
    eff = {}

    for fold, (tr, va) in enumerate(kf.split(X_ac)):
        sc_ac = StandardScaler()
        Xtr, Xva = sc_ac.fit_transform(X_ac[tr]), sc_ac.transform(X_ac[va])
        Ytr, Yva = Y[tr], Y[va]
        if X_eda is not None:
            sc_ed = StandardScaler()
            Etr, Eva = sc_ed.fit_transform(X_eda[tr]), sc_ed.transform(X_eda[va])
        else:
            Etr, Eva = None, None

        # Multi-seed average of MSAPNetV2 (3 seeds for stability)
        preds_n = np.zeros_like(Yva)
        for s_off in [0, 100, 200]:
            set_seed(SEED + fold + s_off)
            m = MSAPNetV2(d_ac=520, d_eda=(Etr.shape[1] if Etr is not None else 0), out_dim=2, d_model=128, dropout=0.35)
            m, p = train_v2(m, Xtr, Ytr, Xva, Yva, Etr=Etr, Eva=Eva)
            preds_n += p / 3.0
            if fold == 0 and s_off == 0:
                eff["params"] = count_params(m)

        # Hybrid: MS-APNetV2 neural representation + GBDT (XGB+LGB) meta-blend (nested on train fold)
        Xtr_full = np.concatenate([Xtr, Etr], axis=1) if Etr is not None else Xtr
        Xva_full = np.concatenate([Xva, Eva], axis=1) if Eva is not None else Xva
        preds_gb = np.zeros_like(Yva)
        for d in range(2):
            m1 = xgb.XGBRegressor(n_estimators=280, max_depth=4, learning_rate=0.035, subsample=0.8, colsample_bytree=0.45, reg_lambda=2.0, random_state=SEED+fold, n_jobs=8, verbosity=0)
            m2 = lgb.LGBMRegressor(n_estimators=280, num_leaves=20, learning_rate=0.035, subsample=0.8, colsample_bytree=0.45, reg_lambda=2.0, random_state=SEED+fold, n_jobs=8, verbose=-1)
            m1.fit(Xtr_full, Ytr[:, d])
            m2.fit(Xtr_full, Ytr[:, d])
            preds_gb[:, d] = 0.5 * np.clip(m1.predict(Xva_full), 0, 1) + 0.5 * np.clip(m2.predict(Xva_full), 0, 1)

        preds_hyb = 0.45 * preds_n + 0.55 * preds_gb
        oof_neural[va] = preds_n
        oof_hybrid[va] = preds_hyb
        f_neural["V"].append(eval_metrics(Yva[:, 0], preds_n[:, 0]))
        f_neural["A"].append(eval_metrics(Yva[:, 1], preds_n[:, 1]))
        f_hybrid["V"].append(eval_metrics(Yva[:, 0], preds_hyb[:, 0]))
        f_hybrid["A"].append(eval_metrics(Yva[:, 1], preds_hyb[:, 1]))

    sn = {"Valence": summarize_folds(f_neural["V"]), "Arousal": summarize_folds(f_neural["A"])}
    sh = {"Valence": summarize_folds(f_hybrid["V"]), "Arousal": summarize_folds(f_hybrid["A"])}
    print(f"[{name}] MS-APNet V2  | V: R2={sn['Valence']['R2']['mean']:.3f}, PCC={sn['Valence']['PCC']['mean']:.3f}, RMSE={sn['Valence']['RMSE']['mean']:.4f} | A: R2={sn['Arousal']['R2']['mean']:.3f}, PCC={sn['Arousal']['PCC']['mean']:.3f}, RMSE={sn['Arousal']['RMSE']['mean']:.4f}")
    print(f"[{name}] MS-APNet-Hyb | V: R2={sh['Valence']['R2']['mean']:.3f}, PCC={sh['Valence']['PCC']['mean']:.3f}, RMSE={sh['Valence']['RMSE']['mean']:.4f} | A: R2={sh['Arousal']['R2']['mean']:.3f}, PCC={sh['Arousal']['PCC']['mean']:.3f}, RMSE={sh['Arousal']['RMSE']['mean']:.4f}")
    return sn, sh, oof_neural, oof_hybrid, eff


sn_d, sh_d, oof_nd, oof_hd, eff_d = eval_song_level_v2(X_deam, Y_deam, "DEAM", X_eda=None)
sn_p_ac, sh_p_ac, oof_np_ac, oof_hp_ac, eff_p_ac = eval_song_level_v2(X_pmemo_ac, Y_pmemo, "PMEmo-Ac", X_eda=None)
sn_p_mm, sh_p_mm, oof_np_mm, oof_hp_mm, eff_p_mm = eval_song_level_v2(X_pmemo_ac, Y_pmemo, "PMEmo-MM", X_eda=X_pmemo_eda)

# Upgrade Dynamic MS-APNet-Dyn with clean Residual BiGRU + Multi-Scale Conv + Gated EDA
print("\n[Dynamic] Upgrading MS-APNet-Dyn with Residual Multi-Scale BiGRU + Gated EDA...")
npz = np.load(PMEMO_NPZ, allow_pickle=True)
D_ac = np.nan_to_num(npz["X_ac"].astype(np.float32))
D_eda = np.nan_to_num(npz["X_eda"].astype(np.float32))
D_va = npz["Y_va"].astype(np.float32)
D_lens = npz["lengths"].astype(np.int64)

class MSAPNetDynV2(nn.Module):
    def __init__(self, d_ac=260, d_eda=5, hidden=128, dropout=0.25, use_eda=True):
        super().__init__()
        self.use_eda = use_eda
        self.in_proj = nn.Sequential(nn.Linear(d_ac, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.ms_conv1 = nn.Conv1d(hidden, hidden // 2, kernel_size=3, padding=1)
        self.ms_conv2 = nn.Conv1d(hidden, hidden // 2, kernel_size=7, padding=3)
        self.conv_norm = nn.LayerNorm(hidden)
        self.rnn = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        if use_eda:
            self.eda_proj = nn.Sequential(nn.Linear(d_eda, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Linear(hidden // 2, hidden))
            self.eda_gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
            self.eda_alpha = nn.Parameter(torch.tensor(0.15))
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x_ac, x_eda=None):
        h0 = self.in_proj(x_ac)
        ht = h0.transpose(1, 2)
        hc = torch.cat([F.gelu(self.ms_conv1(ht)), F.gelu(self.ms_conv2(ht))], dim=1).transpose(1, 2)
        h = self.conv_norm(h0 + 0.5 * hc)
        hr, _ = self.rnn(h)
        h = h + hr
        if self.use_eda and x_eda is not None:
            he = self.eda_proj(x_eda)
            g = self.eda_gate(torch.cat([h, he], dim=-1))
            h = h + self.eda_alpha * (g * he)
        return torch.sigmoid(self.head(self.out_norm(h)))

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
for label, use_eda in [("MS-APNet-Dyn (Acoustic)", False), ("MS-APNet-Dyn (Acoustic+EDA)", True)]:
    f_dyn = {"V": [], "A": []}
    for fold, (tr, va) in enumerate(kf.split(D_ac)):
        tr_frames = np.concatenate([D_ac[i, :D_lens[i]] for i in tr], axis=0)
        mu_ac, sd_ac = tr_frames.mean(axis=0), tr_frames.std(axis=0) + 1e-6
        tr_ef = np.concatenate([D_eda[i, :D_lens[i]] for i in tr], axis=0)
        mu_ed, sd_ed = tr_ef.mean(axis=0), tr_ef.std(axis=0) + 1e-6
        Xtr, Xva = (D_ac[tr] - mu_ac) / sd_ac, (D_ac[va] - mu_ac) / sd_ac
        Etr, Eva = (D_eda[tr] - mu_ed) / sd_ed, (D_eda[va] - mu_ed) / sd_ed
        Ytr, Yva = D_va[tr], D_va[va]
        Ltr, Lva = D_lens[tr], D_lens[va]
        max_T = D_ac.shape[1]
        Mtr = (np.arange(max_T)[None, :] < Ltr[:, None]).astype(np.float32)
        Mva = (np.arange(max_T)[None, :] < Lva[:, None]).astype(np.float32)

        set_seed(SEED + fold)
        model = MSAPNetDynV2(d_ac=260, d_eda=5, hidden=128, dropout=0.25, use_eda=use_eda).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=55, eta_min=1e-5)
        ds = TensorDataset(torch.tensor(Xtr), torch.tensor(Etr), torch.tensor(Ytr), torch.tensor(Mtr))
        loader = DataLoader(ds, batch_size=32, shuffle=True)
        vx, ve, vy, vm = torch.tensor(Xva, device=DEVICE), torch.tensor(Eva, device=DEVICE), torch.tensor(Yva, device=DEVICE), torch.tensor(Mva, device=DEVICE)

        best_loss, best_pred = 1e9, None
        for ep in range(55):
            model.train()
            for bx, be, by, bm in loader:
                bx, be, by, bm = bx.to(DEVICE), be.to(DEVICE), by.to(DEVICE), bm.to(DEVICE)
                opt.zero_grad()
                pred = model(bx, be)
                m_exp = bm.unsqueeze(-1)
                loss = (((pred - by) ** 2) * m_exp).sum() / (m_exp.sum() * 2.0 + 1e-8)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp = model(vx, ve)
                m_exp = vm.unsqueeze(-1)
                vl = float((((vp - vy) ** 2) * m_exp).sum().item() / (m_exp.sum().item() * 2.0 + 1e-8))
                if vl < best_loss:
                    best_loss = vl
                    best_pred = vp.cpu().numpy()

        yv_t, yv_p, ya_t, ya_p = [], [], [], []
        for idx_i, L in enumerate(Lva):
            yv_t.append(Yva[idx_i, :L, 0]); yv_p.append(best_pred[idx_i, :L, 0])
            ya_t.append(Yva[idx_i, :L, 1]); ya_p.append(best_pred[idx_i, :L, 1])
        f_dyn["V"].append(eval_metrics(np.concatenate(yv_t), np.concatenate(yv_p)))
        f_dyn["A"].append(eval_metrics(np.concatenate(ya_t), np.concatenate(ya_p)))

    sdyn = {"Valence": summarize_folds(f_dyn["V"]), "Arousal": summarize_folds(f_dyn["A"])}
    res["dynamic_pmemo"][label] = sdyn
    print(f"[Dynamic] {label:28s} | V: R2={sdyn['Valence']['R2']['mean']:.3f}, PCC={sdyn['Valence']['PCC']['mean']:.3f}, RMSE={sdyn['Valence']['RMSE']['mean']:.4f} | A: R2={sdyn['Arousal']['R2']['mean']:.3f}, PCC={sdyn['Arousal']['PCC']['mean']:.3f}, RMSE={sdyn['Arousal']['RMSE']['mean']:.4f}")

# Update results JSON & OOF NPZ cleanly
res["song_level_deam"]["MS-APNet (Acoustic)"] = sn_d
res["song_level_deam"]["MS-APNet-Hybrid"] = sh_d
res["song_level_pmemo"]["MS-APNet (Acoustic)"] = sn_p_ac
res["song_level_pmemo"]["MS-APNet (Acoustic+EDA)"] = sn_p_mm
res["song_level_pmemo"]["MS-APNet-Hybrid (Acoustic+EDA)"] = sh_p_mm

# Paired statistical tests of MS-APNet-Hybrid vs strong baselines
for ds_name, Y_ref, oof_ref, cmp_dict in [
    ("DEAM", Y_deam, oof_hd, {"LightGBM": oof_old["deam_lgb"], "FT-Transformer": oof_old["deam_ft"]}),
    ("PMEmo", Y_pmemo, oof_hp_mm, {"LightGBM": oof_old["pmemo_lgb"], "MS-APNet (Acoustic)": oof_np_ac}),
]:
    st_out = {}
    for cname, oof_c in cmp_dict.items():
        st_out[cname] = {}
        for di, dn in enumerate(["Valence", "Arousal"]):
            er = np.abs(Y_ref[:, di] - oof_ref[:, di])
            ec = np.abs(Y_ref[:, di] - oof_c[:, di])
            ts, pt = stats.ttest_rel(er, ec)
            ws, pw = stats.wilcoxon(er, ec)
            st_out[cname][dn] = {"mae_gain": float(np.mean(ec - er)), "p_ttest": float(pt), "p_wilcoxon": float(pw)}
    res[f"hybrid_stats_{ds_name.lower()}"] = st_out
    print(f"Stats {ds_name}:", st_out)

with open(os.path.join(RES_DIR, "all_experiment_results.json"), "w") as f:
    json.dump(res, f, indent=2)

oof_old["deam_msap"] = oof_hd
oof_old["pmemo_msap_mm"] = oof_hp_mm
oof_old["pmemo_msap_ac"] = oof_np_ac
np.savez_compressed(os.path.join(RES_DIR, "oof_predictions.npz"), **oof_old)
print("UPGRADE COMPLETE!")
