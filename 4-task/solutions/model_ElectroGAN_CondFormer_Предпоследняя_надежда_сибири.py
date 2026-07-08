import os
import re
import gc
import math
import json
import random
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

# =========================================================
# GPU
# =========================================================
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Enable GPU in Kaggle notebook settings.")

DEVICE = torch.device("cuda:0")
N_GPUS = torch.cuda.device_count()
torch.cuda.set_device(0)

print("CUDA available:", torch.cuda.is_available())
print("GPU count:", N_GPUS)
for i in range(N_GPUS):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
print("Using primary device:", torch.cuda.current_device(), torch.cuda.get_device_name(0))


# =========================================================
# CONFIG
# =========================================================
class CFG:
    DATA_ROOT = Path(__file__).resolve().parents[2] / "input_data"
    OUTPUT_DIR = Path("./gan")
    WEIGHTS_DIR = OUTPUT_DIR / "weights"
    PLOTS_DIR = OUTPUT_DIR / "plots"
    METRICS_DIR = OUTPUT_DIR / "metrics"
    GENERATED_DIR = OUTPUT_DIR / "generated"
    DATASETS_DIR = OUTPUT_DIR / "datasets"

    SEED = 42

    BATCH_SIZE = 64
    NUM_WORKERS = 4

    TRAIN_SIZE = 0.70
    VAL_SIZE = 0.15
    TEST_SIZE = 0.15

    EPOCHS_GAN = 30
    PATIENCE_GAN = 8

    LR_G = 2e-4
    LR_D = 2e-4
    BETAS_G = (0.5, 0.999)
    BETAS_D = (0.5, 0.999)
    WEIGHT_DECAY = 1e-5
    GRAD_CLIP = 5.0

    BASE_CH = 64
    NOISE_DIM = 64
    COND_HIDDEN = 64
    NHEAD = 8
    NUM_TRANSFORMER_LAYERS = 3
    FF_DIM = 256
    DROPOUT = 0.1

    AMP = True
    REQUIRED_COLS = ["time_s", "potential_v", "current_a"]

    W_ADV = 1.0
    W_HUBER = 20.0
    W_CORR = 3.0
    W_PEAK = 4.0
    W_AREA = 3.0
    W_PHYS = 2.0
    W_FM = 1.0

    W_TV = 1.0
    W_CURV = 0.5
    W_EXTREMA = 0.25
    W_TURN = 0.5

    SYNTH_PER_REAL = 2

    SAFE_OPTIONAL_COND_COLS = [
        "cycle_number",
        "quantum_mu",
        "quantum_alpha",
        "quantum_homo",
        "quantum_lumo",
        "quantum_gap",
        "quantum_r2",
        "quantum_zpve",
        "quantum_u0",
        "quantum_u298",
        "quantum_h298",
        "quantum_g298",
        "quantum_cv",
        "MolWt",
        "MolLogP",
        "TPSA",
        "NumHDonors",
        "NumHAcceptors",
        "NumRotatableBonds",
        "RingCount",
        "NumAromaticRings",
        "FractionCSP3",
        "HeavyAtomCount",
        "FormalCharge",
        "MaxPartialCharge",
        "MinPartialCharge",
        "N_count",
        "S_count",
        "O_count",
    ]

    LEAK_COLS = {
        "time_s", "potential_v", "potential_v_norm", "current_a", "current_a_smooth",
        "current_a_norm", "dI_dE", "current_center", "current_scale", "point_idx",
        "branch_id", "cr", "bn", "cn", "ws", "sc", "cs", "pe", "pi", "pq",
    }

    USE_PPM_IN_GENERATOR_CONDITION = True
    USE_CHANNEL_IN_GENERATOR_CONDITION = True
    USE_CYCLE_IN_GENERATOR_CONDITION = True


# =========================================================
# UTILS
# =========================================================
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dirs():
    for p in [
        CFG.OUTPUT_DIR,
        CFG.WEIGHTS_DIR,
        CFG.PLOTS_DIR,
        CFG.METRICS_DIR,
        CFG.GENERATED_DIR,
        CFG.DATASETS_DIR,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def find_all_csv_files(root: Path) -> List[str]:
    files = [str(p) for p in root.rglob("*.csv") if p.is_file()]
    files = sorted(files)
    if not files:
        raise FileNotFoundError(f"No CSV files under {root}")
    return files


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def dtw_distance(x: np.ndarray, y: np.ndarray) -> float:
    n, m = len(x), len(y)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        xi = x[i - 1]
        for j in range(1, m + 1):
            cost = abs(xi - y[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / (n + m))


def compute_curve_features(potential: np.ndarray, current: np.ndarray) -> Dict[str, float]:
    idx_max = int(np.argmax(current))
    idx_min = int(np.argmin(current))

    Epa = float(potential[idx_max])
    Ipa = float(current[idx_max])
    Epc = float(potential[idx_min])
    Ipc = float(current[idx_min])
    deltaE = float(Epa - Epc)

    anodic_area = float(np.trapz(np.clip(current, 0, None), potential))
    cathodic_area = float(np.trapz(np.abs(np.clip(current, None, 0)), potential))

    return {
        "Epa": Epa,
        "Ipa": Ipa,
        "Epc": Epc,
        "Ipc": Ipc,
        "deltaE": deltaE,
        "anodic_area": anodic_area,
        "cathodic_area": cathodic_area,
    }


def ttest_ks(real_vals, fake_vals):
    real_vals = np.asarray(real_vals, dtype=np.float64)
    fake_vals = np.asarray(fake_vals, dtype=np.float64)
    try:
        t_stat, t_p = stats.ttest_ind(real_vals, fake_vals, equal_var=False, nan_policy="omit")
    except Exception:
        t_stat, t_p = np.nan, np.nan
    try:
        ks_stat, ks_p = stats.ks_2samp(real_vals, fake_vals)
    except Exception:
        ks_stat, ks_p = np.nan, np.nan
    return {
        "t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
        "t_pvalue": float(t_p) if np.isfinite(t_p) else np.nan,
        "ks_stat": float(ks_stat) if np.isfinite(ks_stat) else np.nan,
        "ks_pvalue": float(ks_p) if np.isfinite(ks_p) else np.nan,
    }


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim=None, keepdim=False):
    mask = mask.to(x.dtype)
    if dim is None:
        return (x * mask).sum() / mask.sum().clamp_min(1.0)
    return (x * mask).sum(dim=dim, keepdim=keepdim) / mask.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)


def denorm_current(x, mean, std):
    return x * std + mean


# =========================================================
# PATH PARSING
# =========================================================
def extract_metadata_from_path(csv_path: str) -> Dict:
    path = Path(csv_path)
    parts = [p.lower() for p in path.parts]

    inh = -1
    ppm = np.nan
    round_name = ""
    channel = np.nan

    for p in parts:
        m = re.fullmatch(r"inh_(\d+)", p)
        if m:
            inh = int(m.group(1))

        m = re.fullmatch(r"(\d+)\s*ppm", p)
        if m:
            ppm = float(m.group(1))

        if p.startswith("round_"):
            round_name = p
            chm = re.search(r"_ch_(\d+)", p)
            if chm:
                channel = float(chm.group(1))

    return {
        "inh_id": float(inh),
        "ppm": float(ppm) if not np.isnan(ppm) else 0.0,
        "round_name": round_name,
        "channel": float(channel) if not np.isnan(channel) else 0.0,
    }


# =========================================================
# DATA LOADING WITHOUT LEAKS
# =========================================================
def read_one_curve(csv_path: str) -> Dict:
    df = pd.read_csv(csv_path)

    for col in CFG.REQUIRED_COLS:
        if col not in df.columns:
            raise ValueError(f"{csv_path}: required column '{col}' not found")

    meta = extract_metadata_from_path(csv_path)
    row0 = df.iloc[0]

    cond_cols = ["inh_id"]
    cond_vals = [meta["inh_id"]]

    if CFG.USE_PPM_IN_GENERATOR_CONDITION:
        cond_cols.append("ppm")
        cond_vals.append(meta["ppm"])

    if CFG.USE_CHANNEL_IN_GENERATOR_CONDITION:
        cond_cols.append("channel")
        cond_vals.append(meta["channel"])

    if CFG.USE_CYCLE_IN_GENERATOR_CONDITION and "cycle_number" in df.columns:
        val = row0["cycle_number"]
        cond_cols.append("cycle_number")
        cond_vals.append(float(val) if pd.notnull(val) else 0.0)

    for c in CFG.SAFE_OPTIONAL_COND_COLS:
        if c == "cycle_number":
            continue
        if c in df.columns and c not in CFG.LEAK_COLS:
            val = row0[c]
            cond_cols.append(c)
            cond_vals.append(float(val) if pd.notnull(val) else 0.0)

    parent_dir = str(Path(csv_path).parent).lower()

    return {
        "file_path": csv_path,
        "file_name": Path(csv_path).name,
        "time_s": df["time_s"].values.astype(np.float32),
        "potential_v": df["potential_v"].values.astype(np.float32),
        "current_a": df["current_a"].values.astype(np.float32),
        "length": len(df),
        "cond_cols": cond_cols,
        "cond": np.array(cond_vals, dtype=np.float32),
        "ppm": float(meta["ppm"]),
        "inh_id": float(meta["inh_id"]),
        "round_name": meta["round_name"],
        "channel": float(meta["channel"]),
        "group_id": f"{int(meta['inh_id'])}__{int(meta['channel'])}__{parent_dir}",
    }


def unify_condition_columns(curves: List[Dict]) -> Tuple[List[Dict], List[str]]:
    all_cols = []
    for c in curves:
        for col in c["cond_cols"]:
            if col not in all_cols:
                all_cols.append(col)

    new_curves = []
    for c in curves:
        mp = {k: v for k, v in zip(c["cond_cols"], c["cond"])}
        cond = np.array([float(mp.get(col, 0.0)) for col in all_cols], dtype=np.float32)
        cc = c.copy()
        cc["cond_cols"] = all_cols
        cc["cond"] = cond
        new_curves.append(cc)

    return new_curves, all_cols


def load_all_curves(root: Path) -> Tuple[List[Dict], List[str]]:
    csv_files = find_all_csv_files(root)
    curves = []
    for fp in csv_files:
        try:
            curves.append(read_one_curve(fp))
        except Exception as e:
            print(f"[WARN] skip {fp}: {e}")
    if not curves:
        raise RuntimeError("No valid curves loaded")
    curves, cond_cols = unify_condition_columns(curves)
    return curves, cond_cols


# =========================================================
# GROUP SPLIT WITHOUT LEAKS
# =========================================================
def split_curves_groupwise(curves: List[Dict]):
    idx = np.arange(len(curves))
    groups = np.array([c["group_id"] for c in curves])

    gss1 = GroupShuffleSplit(n_splits=1, train_size=CFG.TRAIN_SIZE, random_state=CFG.SEED)
    train_idx, temp_idx = next(gss1.split(idx, groups=groups))

    temp_groups = groups[temp_idx]
    val_ratio_adj = CFG.VAL_SIZE / (CFG.VAL_SIZE + CFG.TEST_SIZE)

    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_ratio_adj, random_state=CFG.SEED + 1)
    val_sub_idx, test_sub_idx = next(gss2.split(temp_idx, groups=temp_groups))

    val_idx = temp_idx[val_sub_idx]
    test_idx = temp_idx[test_sub_idx]

    train_curves = [curves[i] for i in train_idx]
    val_curves = [curves[i] for i in val_idx]
    test_curves = [curves[i] for i in test_idx]

    train_groups = set(c["group_id"] for c in train_curves)
    val_groups = set(c["group_id"] for c in val_curves)
    test_groups = set(c["group_id"] for c in test_curves)

    assert len(train_groups & val_groups) == 0, "Leak detected: train/val groups overlap"
    assert len(train_groups & test_groups) == 0, "Leak detected: train/test groups overlap"
    assert len(val_groups & test_groups) == 0, "Leak detected: val/test groups overlap"

    return train_curves, val_curves, test_curves


# =========================================================
# DATASET FOR GENERATOR
# =========================================================
class CurveDataset(Dataset):
    def __init__(
        self,
        curves: List[Dict],
        cond_scaler: Optional[StandardScaler] = None,
        fit_scaler: bool = False,
        current_mean: Optional[float] = None,
        current_std: Optional[float] = None
    ):
        self.curves = curves

        cond_arr = np.stack([x["cond"] for x in curves], axis=0)
        all_curr = np.concatenate([x["current_a"] for x in curves], axis=0)

        if cond_scaler is None:
            cond_scaler = StandardScaler()

        if fit_scaler:
            cond_scaled = cond_scaler.fit_transform(cond_arr)
        else:
            cond_scaled = cond_scaler.transform(cond_arr)

        if current_mean is None:
            current_mean = float(all_curr.mean())
        if current_std is None:
            current_std = float(all_curr.std() + 1e-8)

        self.cond_scaler = cond_scaler
        self.current_mean = current_mean
        self.current_std = current_std
        self.cond_scaled = cond_scaled.astype(np.float32)

    def __len__(self):
        return len(self.curves)

    def __getitem__(self, idx):
        c = self.curves[idx]
        current_norm = ((c["current_a"] - self.current_mean) / self.current_std).astype(np.float32)

        return {
            "file_name": c["file_name"],
            "time_s": c["time_s"].astype(np.float32),
            "potential_v": c["potential_v"].astype(np.float32),
            "current_norm": current_norm,
            "current_raw": c["current_a"].astype(np.float32),
            "cond": self.cond_scaled[idx].astype(np.float32),
            "ppm": float(c["ppm"]),
            "inh_id": float(c["inh_id"]),
            "channel": float(c["channel"]),
            "length": int(c["length"]),
        }


def collate_fn_curves(batch: List[Dict]):
    max_len = max(x["length"] for x in batch)
    bsz = len(batch)

    time_pad = np.zeros((bsz, max_len), dtype=np.float32)
    pot_pad = np.zeros((bsz, max_len), dtype=np.float32)
    cur_pad = np.zeros((bsz, max_len), dtype=np.float32)
    raw_cur_pad = np.zeros((bsz, max_len), dtype=np.float32)
    mask = np.zeros((bsz, max_len), dtype=np.float32)

    cond = np.stack([x["cond"] for x in batch], axis=0).astype(np.float32)
    ppm = np.array([x["ppm"] for x in batch], dtype=np.float32)
    inh_id = np.array([x["inh_id"] for x in batch], dtype=np.float32)
    channel = np.array([x["channel"] for x in batch], dtype=np.float32)
    lengths = np.array([x["length"] for x in batch], dtype=np.int64)
    file_names = [x["file_name"] for x in batch]

    for i, x in enumerate(batch):
        L = x["length"]
        time_pad[i, :L] = x["time_s"]
        pot_pad[i, :L] = x["potential_v"]
        cur_pad[i, :L] = x["current_norm"]
        raw_cur_pad[i, :L] = x["current_raw"]
        mask[i, :L] = 1.0

    grid = np.stack([time_pad, pot_pad], axis=1)

    return {
        "grid": torch.tensor(grid, dtype=torch.float32),
        "target": torch.tensor(cur_pad[:, None, :], dtype=torch.float32),
        "raw_current": torch.tensor(raw_cur_pad, dtype=torch.float32),
        "cond": torch.tensor(cond, dtype=torch.float32),
        "mask": torch.tensor(mask[:, None, :], dtype=torch.float32),
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "ppm": torch.tensor(ppm, dtype=torch.float32),
        "inh_id": torch.tensor(inh_id, dtype=torch.float32),
        "channel": torch.tensor(channel, dtype=torch.float32),
        "file_names": file_names,
    }


# =========================================================
# MODEL BLOCKS
# =========================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class CondEncoder(nn.Module):
    def __init__(self, cond_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.0):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.block(x))


class Generator(nn.Module):
    def __init__(self, cond_dim: int):
        super().__init__()
        self.cond_enc = CondEncoder(cond_dim, CFG.COND_HIDDEN)
        self.grid_proj = nn.Conv1d(2, CFG.BASE_CH, kernel_size=7, padding=3)
        self.noise_proj = nn.Linear(CFG.NOISE_DIM + CFG.COND_HIDDEN, CFG.BASE_CH)

        self.stem = nn.Sequential(
            ResidualBlock1D(CFG.BASE_CH, kernel_size=7, dropout=0.05),
            ResidualBlock1D(CFG.BASE_CH, kernel_size=5, dropout=0.05),
            ResidualBlock1D(CFG.BASE_CH, kernel_size=3, dropout=0.05),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=CFG.BASE_CH,
            nhead=CFG.NHEAD,
            dim_feedforward=CFG.FF_DIM,
            dropout=CFG.DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pos_enc = PositionalEncoding(CFG.BASE_CH)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=CFG.NUM_TRANSFORMER_LAYERS)

        self.fuse = nn.Sequential(
            nn.Conv1d(CFG.BASE_CH * 2, CFG.BASE_CH, kernel_size=3, padding=1),
            nn.BatchNorm1d(CFG.BASE_CH),
            nn.SiLU(),
            ResidualBlock1D(CFG.BASE_CH, kernel_size=5, dropout=0.05),
            nn.Conv1d(CFG.BASE_CH, CFG.BASE_CH // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(CFG.BASE_CH // 2),
            nn.SiLU(),
            nn.Conv1d(CFG.BASE_CH // 2, 1, kernel_size=1),
        )

    def forward(self, grid, cond, z, mask_1d=None):
        B, _, L = grid.shape
        cond_emb = self.cond_enc(cond)
        nz = self.noise_proj(torch.cat([z, cond_emb], dim=1)).unsqueeze(-1).repeat(1, 1, L)

        x0 = self.grid_proj(grid) + nz
        x_cnn = self.stem(x0)

        x_tr = x_cnn.transpose(1, 2)
        x_tr = self.pos_enc(x_tr)

        src_key_padding_mask = None
        if mask_1d is not None:
            src_key_padding_mask = ~mask_1d.bool()

        x_tr = self.transformer(x_tr, src_key_padding_mask=src_key_padding_mask)
        x_tr = x_tr.transpose(1, 2)

        x = torch.cat([x_cnn, x_tr], dim=1)
        out = self.fuse(x)

        if mask_1d is not None:
            out = out * mask_1d.unsqueeze(1).to(out.dtype)
        return out


class Discriminator(nn.Module):
    def __init__(self, cond_dim: int):
        super().__init__()
        self.cond_enc = CondEncoder(cond_dim, CFG.COND_HIDDEN)

        self.in_conv = spectral_norm(nn.Conv1d(3, CFG.BASE_CH, kernel_size=7, padding=3))

        self.blocks = nn.ModuleList([
            nn.Sequential(
                spectral_norm(nn.Conv1d(CFG.BASE_CH, CFG.BASE_CH * 2, kernel_size=5, stride=2, padding=2)),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                spectral_norm(nn.Conv1d(CFG.BASE_CH * 2, CFG.BASE_CH * 4, kernel_size=5, stride=2, padding=2)),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                spectral_norm(nn.Conv1d(CFG.BASE_CH * 4, CFG.BASE_CH * 4, kernel_size=3, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                spectral_norm(nn.Conv1d(CFG.BASE_CH * 4, CFG.BASE_CH * 4, kernel_size=3, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ),
        ])

        self.cond_proj = nn.Linear(CFG.COND_HIDDEN, CFG.BASE_CH * 4)
        self.head = spectral_norm(nn.Conv1d(CFG.BASE_CH * 4, 1, kernel_size=3, padding=1))

    def forward(self, grid, current, cond, mask_1d=None, return_features=False):
        x = torch.cat([grid, current], dim=1)
        x = self.in_conv(x)

        feats = []
        m = mask_1d

        for block in self.blocks:
            x = block(x)
            feats.append(x)
            if m is not None:
                m = F.interpolate(m.unsqueeze(1).float(), size=x.shape[-1], mode="nearest").squeeze(1)

        cond_emb = self.cond_enc(cond)
        x = x + self.cond_proj(cond_emb).unsqueeze(-1)

        logits_map = self.head(x)
        if m is not None:
            pooled = masked_mean(logits_map, m.unsqueeze(1), dim=(1, 2), keepdim=True)
        else:
            pooled = logits_map.mean(dim=(1, 2), keepdim=True)

        if return_features:
            return pooled, feats
        return pooled


# =========================================================
# LOSSES
# =========================================================
def d_adv_loss(real_logits, fake_logits):
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def g_adv_loss(fake_logits):
    return -fake_logits.mean()


def masked_huber(pred, target, mask, delta=1.0):
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=delta)
    return masked_mean(loss, mask)


def corr_loss_masked(pred, target, mask):
    pred = pred.squeeze(1)
    target = target.squeeze(1)
    mask = mask.squeeze(1)

    pred_mean = masked_mean(pred, mask, dim=1, keepdim=True)
    target_mean = masked_mean(target, mask, dim=1, keepdim=True)

    pred_c = (pred - pred_mean) * mask
    tgt_c = (target - target_mean) * mask

    pred_var = masked_mean(pred_c ** 2, mask, dim=1, keepdim=True)
    tgt_var = masked_mean(tgt_c ** 2, mask, dim=1, keepdim=True)

    cov = masked_mean(pred_c * tgt_c, mask, dim=1, keepdim=True)
    corr = cov / (torch.sqrt(pred_var + 1e-8) * torch.sqrt(tgt_var + 1e-8) + 1e-8)

    return (1.0 - corr.clamp(-1.0, 1.0)).mean()


def peak_loss(pred, target, potential, lengths):
    pred = pred.squeeze(1)
    target = target.squeeze(1)
    losses = []
    for i in range(pred.size(0)):
        L = int(lengths[i].item())
        p = pred[i, :L]
        t = target[i, :L]
        pot = potential[i, :L]
        idx_pmax = torch.argmax(p)
        idx_tmax = torch.argmax(t)
        idx_pmin = torch.argmin(p)
        idx_tmin = torch.argmin(t)
        loss = (
            F.smooth_l1_loss(p[idx_pmax], t[idx_tmax]) +
            F.smooth_l1_loss(pot[idx_pmax], pot[idx_tmax]) +
            F.smooth_l1_loss(p[idx_pmin], t[idx_tmin]) +
            F.smooth_l1_loss(pot[idx_pmin], pot[idx_tmin])
        )
        losses.append(loss)
    return torch.stack(losses).mean()


def area_loss(pred, target, potential, lengths):
    pred = pred.squeeze(1)
    target = target.squeeze(1)
    losses = []
    for i in range(pred.size(0)):
        L = int(lengths[i].item())
        p = pred[i, :L]
        t = target[i, :L]
        pot = potential[i, :L]
        pred_an = torch.trapz(torch.clamp(p, min=0.0), pot)
        true_an = torch.trapz(torch.clamp(t, min=0.0), pot)
        pred_ca = torch.trapz(torch.abs(torch.clamp(p, max=0.0)), pot)
        true_ca = torch.trapz(torch.abs(torch.clamp(t, max=0.0)), pot)
        losses.append(F.smooth_l1_loss(pred_an, true_an) + F.smooth_l1_loss(pred_ca, true_ca))
    return torch.stack(losses).mean()


def feature_matching_loss(real_feats, fake_feats):
    loss = 0.0
    for rf, ff in zip(real_feats, fake_feats):
        loss = loss + F.l1_loss(ff.mean(dim=0), rf.mean(dim=0))
    return loss


def count_extrema_penalty_1d(x):
    d1 = x[1:] - x[:-1]
    s = torch.sign(d1)
    changes = (s[1:] * s[:-1] < 0).float().sum()
    return F.relu(changes - 8.0)


def turn_continuity_penalty_1d(cur, potential):
    turn_idx = torch.argmax(potential)
    left = max(int(turn_idx) - 1, 0)
    right = min(int(turn_idx) + 1, cur.numel() - 1)
    return torch.abs(cur[turn_idx] - cur[left]) + torch.abs(cur[turn_idx] - cur[right])


def physics_loss(pred, potential, lengths):
    pred = pred.squeeze(1)
    losses = []
    for i in range(pred.size(0)):
        L = int(lengths[i].item())
        x = pred[i, :L]
        pot = potential[i, :L]
        if L < 4:
            losses.append(torch.tensor(0.0, device=pred.device))
            continue
        d1 = x[1:] - x[:-1]
        d2 = d1[1:] - d1[:-1]
        tv = torch.abs(d1).mean()
        curv = torch.abs(d2).mean()
        extrema = count_extrema_penalty_1d(x)
        turn = turn_continuity_penalty_1d(x, pot)
        losses.append(CFG.W_TV * tv + CFG.W_CURV * curv + CFG.W_EXTREMA * extrema + CFG.W_TURN * turn)
    return torch.stack(losses).mean()


def total_g_loss(fake_logits, pred, target, mask, potential, lengths, real_feats, fake_feats):
    adv = g_adv_loss(fake_logits)
    huber = masked_huber(pred, target, mask, delta=0.5)
    cor = corr_loss_masked(pred, target, mask)
    pk = peak_loss(pred, target, potential, lengths)
    ar = area_loss(pred, target, potential, lengths)
    fm = feature_matching_loss(real_feats, fake_feats)
    phys = physics_loss(pred, potential, lengths)
    total = (
        CFG.W_ADV * adv +
        CFG.W_HUBER * huber +
        CFG.W_CORR * cor +
        CFG.W_PEAK * pk +
        CFG.W_AREA * ar +
        CFG.W_FM * fm +
        CFG.W_PHYS * phys
    )
    return total


# =========================================================
# GENERATOR TRAINING
# =========================================================
@torch.no_grad()
def evaluate_generator_fast(G, D, loader, dataset):
    G.eval()
    D.eval()

    g_losses, maes, corrs = [], [], []

    for batch in loader:
        grid = batch["grid"].to(DEVICE, non_blocking=True)
        target = batch["target"].to(DEVICE, non_blocking=True)
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask = batch["mask"].to(DEVICE, non_blocking=True)
        lengths = batch["lengths"].to(DEVICE, non_blocking=True)
        potential = grid[:, 1, :]
        mask_1d = mask.squeeze(1)

        z = torch.randn(grid.size(0), CFG.NOISE_DIM, device=DEVICE)
        fake = G(grid, cond, z, mask_1d=mask_1d)

        fake_logits, fake_feats = D(grid, fake, cond, mask_1d=mask_1d, return_features=True)
        _, real_feats = D(grid, target, cond, mask_1d=mask_1d, return_features=True)

        g_loss = total_g_loss(fake_logits, fake, target, mask, potential, lengths, real_feats, fake_feats)
        g_losses.append(float(g_loss.item()))

        fake_np = fake.squeeze(1).detach().cpu().numpy()
        target_np = target.squeeze(1).detach().cpu().numpy()
        lengths_np = lengths.detach().cpu().numpy()

        for f, t, L in zip(fake_np, target_np, lengths_np):
            f = f[:L] * dataset.current_std + dataset.current_mean
            t = t[:L] * dataset.current_std + dataset.current_mean
            maes.append(float(np.mean(np.abs(f - t))))
            corrs.append(float(safe_corr(f, t)))

    return {
        "g_loss": float(np.mean(g_losses)) if g_losses else np.nan,
        "mae": float(np.mean(maes)) if maes else np.nan,
        "corr": float(np.mean(corrs)) if corrs else np.nan,
    }


def plot_training_curves(history: Dict[str, List[float]], save_path: Path, title="Training curves"):
    plt.figure(figsize=(12, 7))
    for k, v in history.items():
        plt.plot(v, label=k)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def train_generator(train_ds, val_ds, cond_dim):
    pin = DEVICE.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=CFG.BATCH_SIZE,
        shuffle=True,
        num_workers=CFG.NUM_WORKERS,
        pin_memory=pin,
        collate_fn=collate_fn_curves,
        persistent_workers=(CFG.NUM_WORKERS > 0),
        prefetch_factor=4 if CFG.NUM_WORKERS > 0 else None,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=CFG.BATCH_SIZE,
        shuffle=False,
        num_workers=CFG.NUM_WORKERS,
        pin_memory=pin,
        collate_fn=collate_fn_curves,
        persistent_workers=(CFG.NUM_WORKERS > 0),
        prefetch_factor=4 if CFG.NUM_WORKERS > 0 else None,
    )

    G = Generator(cond_dim).to(DEVICE)
    D = Discriminator(cond_dim).to(DEVICE)

    opt_G = torch.optim.AdamW(G.parameters(), lr=CFG.LR_G, betas=CFG.BETAS_G, weight_decay=CFG.WEIGHT_DECAY)
    opt_D = torch.optim.AdamW(D.parameters(), lr=CFG.LR_D, betas=CFG.BETAS_D, weight_decay=CFG.WEIGHT_DECAY)

    scaler_g = torch.cuda.amp.GradScaler(enabled=(CFG.AMP and DEVICE.type == "cuda"))
    scaler_d = torch.cuda.amp.GradScaler(enabled=(CFG.AMP and DEVICE.type == "cuda"))

    best_val = float("inf")
    best_corr = -float("inf")
    best_state = None
    bad_epochs = 0

    history = {
        "train_G_loss": [],
        "train_D_loss": [],
        "valid_G_loss": [],
        "valid_MAE": [],
        "valid_CORR": [],
    }

    for epoch in range(1, CFG.EPOCHS_GAN + 1):
        G.train()
        D.train()

        epoch_g_losses = []
        epoch_d_losses = []

        for batch in train_loader:
            grid = batch["grid"].to(DEVICE, non_blocking=True)
            target = batch["target"].to(DEVICE, non_blocking=True)
            cond = batch["cond"].to(DEVICE, non_blocking=True)
            mask = batch["mask"].to(DEVICE, non_blocking=True)
            lengths = batch["lengths"].to(DEVICE, non_blocking=True)

            potential = grid[:, 1, :]
            mask_1d = mask.squeeze(1)
            bsz = grid.size(0)

            opt_D.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(CFG.AMP and DEVICE.type == "cuda")):
                z = torch.randn(bsz, CFG.NOISE_DIM, device=DEVICE)
                with torch.no_grad():
                    fake_detached = G(grid, cond, z, mask_1d=mask_1d)

                real_logits = D(grid, target, cond, mask_1d=mask_1d)
                fake_logits = D(grid, fake_detached, cond, mask_1d=mask_1d)
                d_loss = d_adv_loss(real_logits, fake_logits)

            scaler_d.scale(d_loss).backward()
            scaler_d.unscale_(opt_D)
            torch.nn.utils.clip_grad_norm_(D.parameters(), CFG.GRAD_CLIP)
            scaler_d.step(opt_D)
            scaler_d.update()

            opt_G.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(CFG.AMP and DEVICE.type == "cuda")):
                z = torch.randn(bsz, CFG.NOISE_DIM, device=DEVICE)
                fake = G(grid, cond, z, mask_1d=mask_1d)
                fake_logits, fake_feats = D(grid, fake, cond, mask_1d=mask_1d, return_features=True)
                _, real_feats = D(grid, target, cond, mask_1d=mask_1d, return_features=True)
                g_loss = total_g_loss(fake_logits, fake, target, mask, potential, lengths, real_feats, fake_feats)

            scaler_g.scale(g_loss).backward()
            scaler_g.unscale_(opt_G)
            torch.nn.utils.clip_grad_norm_(G.parameters(), CFG.GRAD_CLIP)
            scaler_g.step(opt_G)
            scaler_g.update()

            epoch_g_losses.append(float(g_loss.item()))
            epoch_d_losses.append(float(d_loss.item()))

        train_g = float(np.mean(epoch_g_losses))
        train_d = float(np.mean(epoch_d_losses))
        val_metrics = evaluate_generator_fast(G, D, val_loader, val_ds)

        history["train_G_loss"].append(train_g)
        history["train_D_loss"].append(train_d)
        history["valid_G_loss"].append(val_metrics["g_loss"])
        history["valid_MAE"].append(val_metrics["mae"])
        history["valid_CORR"].append(val_metrics["corr"])

        print(
            f"[GAN] Epoch {epoch:03d} | train_G={train_g:.6f} train_D={train_d:.6f} | "
            f"valid_G={val_metrics['g_loss']:.6f} valid_MAE={val_metrics['mae']:.6f} valid_CORR={val_metrics['corr']:.6f}"
        )

        improved = (
            (val_metrics["mae"] < best_val - 1e-8) or
            (abs(val_metrics["mae"] - best_val) < 1e-8 and val_metrics["corr"] > best_corr)
        )

        if improved:
            best_val = val_metrics["mae"]
            best_corr = val_metrics["corr"]
            best_state = {
                "G": G.state_dict(),
                "D": D.state_dict(),
                "history": history,
                "cond_dim": cond_dim,
            }
            torch.save(best_state, CFG.WEIGHTS_DIR / "best_gan.pth")
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= CFG.PATIENCE_GAN:
            print(f"[GAN] Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        G.load_state_dict(best_state["G"])
        D.load_state_dict(best_state["D"])

    torch.save({"G": G.state_dict(), "D": D.state_dict(), "history": history, "cond_dim": cond_dim}, CFG.WEIGHTS_DIR / "last_gan.pth")
    return G, D, history


# =========================================================
# GENERATION / EVAL OF SYNTHETIC CURVES
# =========================================================
@torch.no_grad()
def generate_one(G, grid, cond, mask_1d):
    z = torch.randn(grid.size(0), CFG.NOISE_DIM, device=DEVICE)
    return G(grid, cond, z, mask_1d=mask_1d)


@torch.no_grad()
def save_real_vs_generated_plots(G, dataset, split_name="test", n_samples=5):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    for i, batch in enumerate(loader):
        if i >= n_samples:
            break

        grid = batch["grid"].to(DEVICE, non_blocking=True)
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        lengths = batch["lengths"].cpu().numpy()
        mask_1d = batch["mask"].to(DEVICE, non_blocking=True).squeeze(1)

        L = int(lengths[0])
        pot = batch["grid"][0, 1, :L].cpu().numpy()
        real = batch["raw_current"][0, :L].cpu().numpy()

        preds = []
        for _ in range(3):
            pred = generate_one(G, grid, cond, mask_1d).squeeze().detach().cpu().numpy()[:L]
            pred = denorm_current(pred, dataset.current_mean, dataset.current_std)
            preds.append(pred)

        plt.figure(figsize=(10, 6))
        plt.plot(pot, real, linewidth=2.5, label="Real")
        for j, pred in enumerate(preds):
            plt.plot(pot, pred, alpha=0.8, label=f"Generated {j+1}")
        plt.xlabel("Potential (V)")
        plt.ylabel("Current (A)")
        plt.title(f"Real vs Generated | {split_name} | sample {i}")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(CFG.PLOTS_DIR / f"real_vs_generated_{split_name}_{i}.png", dpi=180)
        plt.close()


@torch.no_grad()
def save_stochasticity_plot(G, dataset, idx=0, n_samples=5):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    chosen = None
    for i, batch in enumerate(loader):
        if i == idx:
            chosen = batch
            break
    if chosen is None:
        return

    grid = chosen["grid"].to(DEVICE, non_blocking=True)
    cond = chosen["cond"].to(DEVICE, non_blocking=True)
    mask_1d = chosen["mask"].to(DEVICE, non_blocking=True).squeeze(1)
    L = int(chosen["lengths"][0].item())

    pot = chosen["grid"][0, 1, :L].cpu().numpy()
    real = chosen["raw_current"][0, :L].cpu().numpy()

    generated = []
    plt.figure(figsize=(10, 6))
    plt.plot(pot, real, linewidth=2.5, label="Real")

    for k in range(n_samples):
        pred = generate_one(G, grid, cond, mask_1d).squeeze().detach().cpu().numpy()[:L]
        pred = denorm_current(pred, dataset.current_mean, dataset.current_std)
        generated.append(pred)
        plt.plot(pot, pred, alpha=0.8, label=f"Sample {k+1}")

    plt.xlabel("Potential (V)")
    plt.ylabel("Current (A)")
    plt.title("Stochastic generation for same condition")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(CFG.PLOTS_DIR / "stochasticity_demo.png", dpi=180)
    plt.close()

    pairwise_mae = []
    for i in range(len(generated)):
        for j in range(i + 1, len(generated)):
            pairwise_mae.append(float(np.mean(np.abs(generated[i] - generated[j]))))

    with open(CFG.METRICS_DIR / "stochasticity.json", "w", encoding="utf-8") as f:
        json.dump({
            "pairwise_mae_mean": float(np.mean(pairwise_mae)) if pairwise_mae else 0.0,
            "pairwise_mae_std": float(np.std(pairwise_mae)) if pairwise_mae else 0.0
        }, f, ensure_ascii=False, indent=2)


@torch.no_grad()
def save_ppm_effect_plot(G, dataset, cond_scaler, cond_cols, idx=0):
    if "ppm" not in cond_cols:
        return

    ppm_pos = cond_cols.index("ppm")
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)

    chosen = None
    for i, batch in enumerate(loader):
        if i == idx:
            chosen = batch
            break
    if chosen is None:
        return

    grid = chosen["grid"].to(DEVICE, non_blocking=True)
    cond = chosen["cond"].cpu().numpy()
    mask_1d = chosen["mask"].to(DEVICE, non_blocking=True).squeeze(1)
    L = int(chosen["lengths"][0].item())

    pot = chosen["grid"][0, 1, :L].cpu().numpy()
    cond_raw = cond_scaler.inverse_transform(cond)[0]

    plt.figure(figsize=(10, 6))
    for ppm in [0, 2, 6, 10, 20, 30, 40, 60, 80]:
        cond_new = cond_raw.copy()
        cond_new[ppm_pos] = ppm
        cond_scaled = cond_scaler.transform(cond_new.reshape(1, -1))
        cond_tensor = torch.tensor(cond_scaled, dtype=torch.float32, device=DEVICE)

        pred = generate_one(G, grid, cond_tensor, mask_1d).squeeze().detach().cpu().numpy()[:L]
        pred = denorm_current(pred, dataset.current_mean, dataset.current_std)
        plt.plot(pot, pred, alpha=0.85, label=f"{ppm} ppm")

    plt.xlabel("Potential (V)")
    plt.ylabel("Current (A)")
    plt.title("Effect of ppm on generated curve")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(CFG.PLOTS_DIR / "ppm_effect.png", dpi=180)
    plt.close()


@torch.no_grad()
def evaluate_full_dataset(G, dataset, split_name="test"):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    rows = []

    for i, batch in enumerate(loader):
        grid = batch["grid"].to(DEVICE, non_blocking=True)
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask_1d = batch["mask"].to(DEVICE, non_blocking=True).squeeze(1)

        L = int(batch["lengths"][0].item())
        pred = generate_one(G, grid, cond, mask_1d).squeeze().detach().cpu().numpy()[:L]
        pred = denorm_current(pred, dataset.current_mean, dataset.current_std)

        real = batch["raw_current"][0, :L].cpu().numpy()
        pot = batch["grid"][0, 1, :L].cpu().numpy()
        ppm = float(batch["ppm"][0].item())

        mae = float(np.mean(np.abs(real - pred)))
        dtw = float(dtw_distance(real, pred))
        corr = float(safe_corr(real, pred))

        real_feat = compute_curve_features(pot, real)
        fake_feat = compute_curve_features(pot, pred)

        rows.append({
            "idx": i,
            "file_name": batch["file_names"][0],
            "split": split_name,
            "ppm": ppm,
            "mae": mae,
            "dtw": dtw,
            "corr": corr,
            "real_Epa": real_feat["Epa"],
            "fake_Epa": fake_feat["Epa"],
            "real_Ipa": real_feat["Ipa"],
            "fake_Ipa": fake_feat["Ipa"],
            "real_Epc": real_feat["Epc"],
            "fake_Epc": fake_feat["Epc"],
            "real_Ipc": real_feat["Ipc"],
            "fake_Ipc": fake_feat["Ipc"],
            "real_deltaE": real_feat["deltaE"],
            "fake_deltaE": fake_feat["deltaE"],
            "real_anodic_area": real_feat["anodic_area"],
            "fake_anodic_area": fake_feat["anodic_area"],
            "real_cathodic_area": real_feat["cathodic_area"],
            "fake_cathodic_area": fake_feat["cathodic_area"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(CFG.METRICS_DIR / f"per_curve_metrics_{split_name}.csv", index=False)

    summary = {
        "mae_mean": float(df["mae"].mean()),
        "mae_std": float(df["mae"].std()),
        "dtw_mean": float(df["dtw"].mean()),
        "dtw_std": float(df["dtw"].std()),
        "corr_mean": float(df["corr"].mean()),
        "corr_std": float(df["corr"].std()),
        "Epa_abs_err_mean": float(np.mean(np.abs(df["real_Epa"] - df["fake_Epa"]))),
        "Ipa_abs_err_mean": float(np.mean(np.abs(df["real_Ipa"] - df["fake_Ipa"]))),
        "Epc_abs_err_mean": float(np.mean(np.abs(df["real_Epc"] - df["fake_Epc"]))),
        "Ipc_abs_err_mean": float(np.mean(np.abs(df["real_Ipc"] - df["fake_Ipc"]))),
        "deltaE_abs_err_mean": float(np.mean(np.abs(df["real_deltaE"] - df["fake_deltaE"]))),
        "anodic_area_abs_err_mean": float(np.mean(np.abs(df["real_anodic_area"] - df["fake_anodic_area"]))),
        "cathodic_area_abs_err_mean": float(np.mean(np.abs(df["real_cathodic_area"] - df["fake_cathodic_area"]))),
    }

    stat_tests = {
        "Epa": ttest_ks(df["real_Epa"], df["fake_Epa"]),
        "Ipa": ttest_ks(df["real_Ipa"], df["fake_Ipa"]),
        "Epc": ttest_ks(df["real_Epc"], df["fake_Epc"]),
        "Ipc": ttest_ks(df["real_Ipc"], df["fake_Ipc"]),
        "deltaE": ttest_ks(df["real_deltaE"], df["fake_deltaE"]),
        "anodic_area": ttest_ks(df["real_anodic_area"], df["fake_anodic_area"]),
        "cathodic_area": ttest_ks(df["real_cathodic_area"], df["fake_cathodic_area"]),
    }

    with open(CFG.METRICS_DIR / f"summary_metrics_{split_name}.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "stat_tests": stat_tests}, f, ensure_ascii=False, indent=2)

    return df, summary, stat_tests


@torch.no_grad()
def save_generated_csv(G, dataset, split_name="test"):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    rows = []

    for i, batch in enumerate(loader):
        grid = batch["grid"].to(DEVICE, non_blocking=True)
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask_1d = batch["mask"].to(DEVICE, non_blocking=True).squeeze(1)

        L = int(batch["lengths"][0].item())
        pred = generate_one(G, grid, cond, mask_1d).squeeze().detach().cpu().numpy()[:L]
        pred = denorm_current(pred, dataset.current_mean, dataset.current_std)

        time_s = batch["grid"][0, 0, :L].cpu().numpy()
        pot = batch["grid"][0, 1, :L].cpu().numpy()
        real = batch["raw_current"][0, :L].cpu().numpy()
        ppm = float(batch["ppm"][0].item())
        file_name = batch["file_names"][0]

        for j in range(L):
            rows.append({
                "sample_idx": i,
                "file_name": file_name,
                "split": split_name,
                "point_idx": j,
                "time_s": float(time_s[j]),
                "potential_v": float(pot[j]),
                "real_current_a": float(real[j]),
                "generated_current_a": float(pred[j]),
                "ppm": ppm,
            })

    pd.DataFrame(rows).to_csv(CFG.GENERATED_DIR / f"generated_vs_real_{split_name}.csv", index=False)


# =========================================================
# SYNTHETIC DATASET BUILDING
# =========================================================
@torch.no_grad()
def generate_synthetic_train_samples(G, train_ds, train_curves):
    loader = DataLoader(train_ds, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    synthetic_samples = []

    for i, batch in enumerate(loader):
        grid = batch["grid"].to(DEVICE, non_blocking=True)
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask_1d = batch["mask"].to(DEVICE, non_blocking=True).squeeze(1)
        L = int(batch["lengths"][0].item())

        time_s = batch["grid"][0, 0, :L].cpu().numpy()
        pot = batch["grid"][0, 1, :L].cpu().numpy()
        src_curve = train_curves[i]

        for k in range(CFG.SYNTH_PER_REAL):
            pred = generate_one(G, grid, cond, mask_1d).squeeze().detach().cpu().numpy()[:L]
            pred = denorm_current(pred, train_ds.current_mean, train_ds.current_std)

            synthetic_samples.append({
                "sample_idx": i,
                "synthetic_id": f"synthetic_{i}_{k}",
                "file_name": f"synthetic_{i}_{k}_{src_curve['file_name']}",
                "source_file_name": src_curve["file_name"],
                "split": "train_synthetic",
                "point_idx": np.arange(L, dtype=np.int64),
                "time_s": time_s.astype(np.float32),
                "potential_v": pot.astype(np.float32),
                "generated_current_a": pred.astype(np.float32),
                "ppm": float(src_curve["ppm"]),
            })

    return synthetic_samples


def flatten_real_curves(curves: List[Dict], split_name: str):
    rows = []
    for i, c in enumerate(curves):
        L = len(c["time_s"])
        for j in range(L):
            rows.append({
                "sample_idx": i,
                "file_name": c["file_name"],
                "split": split_name,
                "point_idx": j,
                "time_s": float(c["time_s"][j]),
                "potential_v": float(c["potential_v"][j]),
                "current_a": float(c["current_a"][j]),
                "ppm": float(c["ppm"]),
                "inh_id": float(c["inh_id"]),
                "channel": float(c["channel"]),
            })
    return pd.DataFrame(rows)


def flatten_synthetic_samples(synthetic_samples: List[Dict]):
    rows = []
    for s in synthetic_samples:
        L = len(s["time_s"])
        for j in range(L):
            rows.append({
                "sample_idx": int(s["sample_idx"]),
                "synthetic_id": s["synthetic_id"],
                "file_name": s["file_name"],
                "source_file_name": s["source_file_name"],
                "split": s["split"],
                "point_idx": int(s["point_idx"][j]),
                "time_s": float(s["time_s"][j]),
                "potential_v": float(s["potential_v"][j]),
                "current_a": float(s["generated_current_a"][j]),
                "ppm": float(s["ppm"]),
            })
    return pd.DataFrame(rows)


# =========================================================
# MAIN
# =========================================================
def main():
    seed_everything(CFG.SEED)
    ensure_dirs()

    print("=" * 80)
    print("1. Load all curves")
    print("=" * 80)
    curves, cond_cols = load_all_curves(CFG.DATA_ROOT)
    print(f"Loaded curves: {len(curves)}")
    print(f"Condition columns used (safe only): {cond_cols}")
    print(f"Lengths stats: min={min(x['length'] for x in curves)}, max={max(x['length'] for x in curves)}")
    print(f"Using device: {DEVICE}")
    print(f"GPU count visible to torch: {N_GPUS}")

    pd.DataFrame({
        "file_name": [x["file_name"] for x in curves],
        "ppm": [x["ppm"] for x in curves],
        "inh_id": [x["inh_id"] for x in curves],
        "channel": [x["channel"] for x in curves],
        "group_id": [x["group_id"] for x in curves],
        "length": [x["length"] for x in curves],
    }).to_csv(CFG.OUTPUT_DIR / "loaded_curves.csv", index=False)

    with open(CFG.OUTPUT_DIR / "condition_columns.json", "w", encoding="utf-8") as f:
        json.dump(cond_cols, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("2. Group split train / valid / test")
    print("=" * 80)
    train_curves, val_curves, test_curves = split_curves_groupwise(curves)
    print(f"Train: {len(train_curves)}")
    print(f"Valid: {len(val_curves)}")
    print(f"Test : {len(test_curves)}")

    split_info = {
        "train_size": len(train_curves),
        "val_size": len(val_curves),
        "test_size": len(test_curves),
        "train_groups": len(set(c["group_id"] for c in train_curves)),
        "val_groups": len(set(c["group_id"] for c in val_curves)),
        "test_groups": len(set(c["group_id"] for c in test_curves)),
    }
    with open(CFG.OUTPUT_DIR / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("3. Build generator datasets")
    print("=" * 80)
    cond_scaler = StandardScaler()

    train_ds = CurveDataset(train_curves, cond_scaler=cond_scaler, fit_scaler=True)
    val_ds = CurveDataset(
        val_curves,
        cond_scaler=train_ds.cond_scaler,
        fit_scaler=False,
        current_mean=train_ds.current_mean,
        current_std=train_ds.current_std
    )
    test_ds = CurveDataset(
        test_curves,
        cond_scaler=train_ds.cond_scaler,
        fit_scaler=False,
        current_mean=train_ds.current_mean,
        current_std=train_ds.current_std
    )

    cond_dim = train_ds.cond_scaled.shape[1]

    training_info = {
        "generator_epochs": CFG.EPOCHS_GAN,
        "generator_patience": CFG.PATIENCE_GAN,
        "batch_size_generator": CFG.BATCH_SIZE,
        "optimizer_G": "AdamW",
        "optimizer_D": "AdamW",
        "lr_G": CFG.LR_G,
        "lr_D": CFG.LR_D,
        "betas_G": CFG.BETAS_G,
        "betas_D": CFG.BETAS_D,
        "weight_decay": CFG.WEIGHT_DECAY,
        "grad_clip": CFG.GRAD_CLIP,
        "device": str(DEVICE),
        "gpu_count": N_GPUS,
        "seed": CFG.SEED,
        "condition_columns": cond_cols,
        "safe_optional_condition_columns": CFG.SAFE_OPTIONAL_COND_COLS,
        "forbidden_leak_columns": sorted(list(CFG.LEAK_COLS)),
        "variable_length_with_padding_mask": True,
        "synthetic_per_real": CFG.SYNTH_PER_REAL,
    }
    with open(CFG.OUTPUT_DIR / "training_info.json", "w", encoding="utf-8") as f:
        json.dump(training_info, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("4. Train generator on TRAIN only, validate on VALID only")
    print("=" * 80)
    G, D, gan_history = train_generator(train_ds, val_ds, cond_dim)

    print("=" * 80)
    print("5. Save GAN training curves")
    print("=" * 80)
    plot_training_curves(gan_history, CFG.PLOTS_DIR / "gan_training_curves.png", title="GAN training curves")

    print("=" * 80)
    print("6. Evaluate generator on TEST once")
    print("=" * 80)
    test_df, test_summary, test_stats = evaluate_full_dataset(G, test_ds, split_name="test")

    print("Generator test summary:")
    for k, v in test_summary.items():
        print(f"{k}: {v:.6f}")

    print("=" * 80)
    print("7. Save generator plots and generated signals")
    print("=" * 80)
    save_real_vs_generated_plots(G, test_ds, split_name="test", n_samples=5)
    save_stochasticity_plot(G, test_ds, idx=0, n_samples=5)
    save_ppm_effect_plot(G, test_ds, train_ds.cond_scaler, cond_cols, idx=0)
    save_generated_csv(G, test_ds, split_name="test")

    print("=" * 80)
    print("8. Create real and synthetic datasets")
    print("=" * 80)
    real_train_df = flatten_real_curves(train_curves, "train_real")
    real_val_df = flatten_real_curves(val_curves, "val_real")
    real_test_df = flatten_real_curves(test_curves, "test_real")

    synthetic_train_samples = generate_synthetic_train_samples(G, train_ds, train_curves)
    synthetic_train_df = flatten_synthetic_samples(synthetic_train_samples)

    real_train_df.to_csv(CFG.DATASETS_DIR / "train_real.csv", index=False)
    real_val_df.to_csv(CFG.DATASETS_DIR / "val_real.csv", index=False)
    real_test_df.to_csv(CFG.DATASETS_DIR / "test_real.csv", index=False)
    synthetic_train_df.to_csv(CFG.DATASETS_DIR / "train_synthetic.csv", index=False)

    merged_train_df = pd.concat(
        [
            real_train_df.assign(source_type="real"),
            synthetic_train_df.assign(source_type="synthetic")
        ],
        axis=0,
        ignore_index=True
    )
    merged_train_df.to_csv(CFG.DATASETS_DIR / "train_real_plus_synthetic.csv", index=False)

    dataset_sizes = pd.DataFrame({
        "dataset": [
            "train_real_rows",
            "val_real_rows",
            "test_real_rows",
            "train_synthetic_rows",
            "train_real_plus_synthetic_rows",
            "train_real_curves",
            "val_real_curves",
            "test_real_curves",
            "train_synthetic_curves",
        ],
        "size": [
            len(real_train_df),
            len(real_val_df),
            len(real_test_df),
            len(synthetic_train_df),
            len(merged_train_df),
            len(train_curves),
            len(val_curves),
            len(test_curves),
            len(synthetic_train_samples),
        ]
    })
    dataset_sizes.to_csv(CFG.DATASETS_DIR / "dataset_sizes.csv", index=False)

    print(dataset_sizes)

    print("=" * 80)
    print("DONE")
    print("=" * 80)
    print("Saved to:", CFG.OUTPUT_DIR.resolve())

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
