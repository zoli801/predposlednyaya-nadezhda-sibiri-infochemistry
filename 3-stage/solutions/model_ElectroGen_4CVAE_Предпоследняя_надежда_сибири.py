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
from torch.utils.data import Dataset, DataLoader


import shutil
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
    OUTPUT_DIR = Path("./fullcvae")
    WEIGHTS_DIR = OUTPUT_DIR / "weights"
    PLOTS_DIR = OUTPUT_DIR / "plots"
    METRICS_DIR = OUTPUT_DIR / "metrics"
    GENERATED_DIR = OUTPUT_DIR / "generated"
    DATASETS_DIR = OUTPUT_DIR / "datasets"

    SEED = 42

    BATCH_SIZE = 48
    NUM_WORKERS = 4

    TRAIN_SIZE = 0.70
    VAL_SIZE = 0.15
    TEST_SIZE = 0.15

    EPOCHS = 67
    PATIENCE = 12

    LR = 2e-4
    WEIGHT_DECAY = 1e-5
    GRAD_CLIP = 5.0

    BASE_CH = 96
    LATENT_DIM = 96
    COND_HIDDEN = 64
    NHEAD = 8
    NUM_TRANSFORMER_LAYERS = 3
    FF_DIM = 320
    DROPOUT = 0.1

    AMP = True
    REQUIRED_COLS = ["time_s", "potential_v", "current_a"]

    # loss weights
    W_SEQ = 20.0
    W_PPM = 8.0
    W_KL = 0.02
    W_CURR_CORR = 3.0
    W_CURR_PEAK = 3.0
    W_CURR_AREA = 2.0
    W_CURR_PHYS = 2.0

    W_TIME_MONO = 0.5
    W_POT_SMOOTH = 0.2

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
        "ppm",  # ppm предсказываем, поэтому не даем его в condition
    }

    # ppm не используем в condition, так как его модель должна предсказывать
    USE_CHANNEL_IN_CONDITION = True
    USE_CYCLE_IN_CONDITION = True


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

def zip_output_dir(output_dir: Path):
    zip_base = str(output_dir)
    shutil.make_archive(zip_base, "zip", root_dir=output_dir)
    return Path(zip_base + ".zip")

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


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim=None, keepdim=False):
    mask = mask.to(x.dtype)
    if dim is None:
        return (x * mask).sum() / mask.sum().clamp_min(1.0)
    return (x * mask).sum(dim=dim, keepdim=keepdim) / mask.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)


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
# DATA LOADING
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

    if CFG.USE_CHANNEL_IN_CONDITION:
        cond_cols.append("channel")
        cond_vals.append(meta["channel"])

    if CFG.USE_CYCLE_IN_CONDITION and "cycle_number" in df.columns:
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
# SPLIT WITHOUT LEAKS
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

    assert len(train_groups & val_groups) == 0, "Leak detected: train/val overlap"
    assert len(train_groups & test_groups) == 0, "Leak detected: train/test overlap"
    assert len(val_groups & test_groups) == 0, "Leak detected: val/test overlap"

    return train_curves, val_curves, test_curves


# =========================================================
# DATASET
# =========================================================
class CurveDataset(Dataset):
    def __init__(
        self,
        curves: List[Dict],
        cond_scaler: Optional[StandardScaler] = None,
        fit_scaler: bool = False,
        seq_mean: Optional[np.ndarray] = None,
        seq_std: Optional[np.ndarray] = None,
        ppm_mean: Optional[float] = None,
        ppm_std: Optional[float] = None,
    ):
        self.curves = curves

        cond_arr = np.stack([x["cond"] for x in curves], axis=0)
        ppm_arr = np.array([x["ppm"] for x in curves], dtype=np.float32)

        all_time = np.concatenate([x["time_s"] for x in curves], axis=0)
        all_pot = np.concatenate([x["potential_v"] for x in curves], axis=0)
        all_cur = np.concatenate([x["current_a"] for x in curves], axis=0)
        all_seq = np.stack([all_time, all_pot, all_cur], axis=0)

        if cond_scaler is None:
            cond_scaler = StandardScaler()

        if fit_scaler:
            cond_scaled = cond_scaler.fit_transform(cond_arr)
        else:
            cond_scaled = cond_scaler.transform(cond_arr)

        if seq_mean is None:
            seq_mean = all_seq.mean(axis=1).astype(np.float32)
        if seq_std is None:
            seq_std = (all_seq.std(axis=1) + 1e-8).astype(np.float32)

        if ppm_mean is None:
            ppm_mean = float(ppm_arr.mean())
        if ppm_std is None:
            ppm_std = float(ppm_arr.std() + 1e-8)

        self.cond_scaler = cond_scaler
        self.cond_scaled = cond_scaled.astype(np.float32)
        self.seq_mean = seq_mean.astype(np.float32)
        self.seq_std = seq_std.astype(np.float32)
        self.ppm_mean = ppm_mean
        self.ppm_std = ppm_std

    def __len__(self):
        return len(self.curves)

    def __getitem__(self, idx):
        c = self.curves[idx]

        time_norm = ((c["time_s"] - self.seq_mean[0]) / self.seq_std[0]).astype(np.float32)
        pot_norm = ((c["potential_v"] - self.seq_mean[1]) / self.seq_std[1]).astype(np.float32)
        cur_norm = ((c["current_a"] - self.seq_mean[2]) / self.seq_std[2]).astype(np.float32)
        ppm_norm = np.float32((c["ppm"] - self.ppm_mean) / self.ppm_std)

        return {
            "file_name": c["file_name"],
            "time_s": c["time_s"].astype(np.float32),
            "potential_v": c["potential_v"].astype(np.float32),
            "current_a": c["current_a"].astype(np.float32),
            "seq_norm": np.stack([time_norm, pot_norm, cur_norm], axis=0).astype(np.float32),
            "cond": self.cond_scaled[idx].astype(np.float32),
            "ppm": np.float32(c["ppm"]),
            "ppm_norm": ppm_norm,
            "inh_id": float(c["inh_id"]),
            "channel": float(c["channel"]),
            "length": int(c["length"]),
        }


def collate_fn_curves(batch: List[Dict]):
    max_len = max(x["length"] for x in batch)
    bsz = len(batch)

    seq_pad = np.zeros((bsz, 3, max_len), dtype=np.float32)
    raw_seq = np.zeros((bsz, 3, max_len), dtype=np.float32)
    mask = np.zeros((bsz, max_len), dtype=np.float32)

    cond = np.stack([x["cond"] for x in batch], axis=0).astype(np.float32)
    ppm = np.array([x["ppm"] for x in batch], dtype=np.float32)
    ppm_norm = np.array([x["ppm_norm"] for x in batch], dtype=np.float32)
    inh_id = np.array([x["inh_id"] for x in batch], dtype=np.float32)
    channel = np.array([x["channel"] for x in batch], dtype=np.float32)
    lengths = np.array([x["length"] for x in batch], dtype=np.int64)
    file_names = [x["file_name"] for x in batch]

    for i, x in enumerate(batch):
        L = x["length"]
        seq_pad[i, :, :L] = x["seq_norm"]
        raw_seq[i, 0, :L] = x["time_s"]
        raw_seq[i, 1, :L] = x["potential_v"]
        raw_seq[i, 2, :L] = x["current_a"]
        mask[i, :L] = 1.0

    return {
        "target_seq": torch.tensor(seq_pad, dtype=torch.float32),
        "raw_seq": torch.tensor(raw_seq, dtype=torch.float32),
        "cond": torch.tensor(cond, dtype=torch.float32),
        "mask": torch.tensor(mask[:, None, :], dtype=torch.float32),
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "ppm": torch.tensor(ppm, dtype=torch.float32),
        "ppm_norm": torch.tensor(ppm_norm, dtype=torch.float32),
        "inh_id": torch.tensor(inh_id, dtype=torch.float32),
        "channel": torch.tensor(channel, dtype=torch.float32),
        "file_names": file_names,
    }


# =========================================================
# MODEL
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


class Encoder(nn.Module):
    def __init__(self, cond_dim: int):
        super().__init__()
        self.cond_enc = CondEncoder(cond_dim, CFG.COND_HIDDEN)
        self.in_proj = nn.Conv1d(3, CFG.BASE_CH, kernel_size=7, padding=3)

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

        self.mu = nn.Linear(CFG.BASE_CH + CFG.COND_HIDDEN, CFG.LATENT_DIM)
        self.logvar = nn.Linear(CFG.BASE_CH + CFG.COND_HIDDEN, CFG.LATENT_DIM)

    def forward(self, target_seq, cond, mask_1d=None):
        cond_emb = self.cond_enc(cond)

        x = self.in_proj(target_seq)
        x = self.stem(x)

        x_tr = x.transpose(1, 2)
        x_tr = self.pos_enc(x_tr)

        src_key_padding_mask = None
        if mask_1d is not None:
            src_key_padding_mask = ~mask_1d.bool()

        x_tr = self.transformer(x_tr, src_key_padding_mask=src_key_padding_mask)

        if mask_1d is not None:
            pooled = masked_mean(x_tr, mask_1d.unsqueeze(-1), dim=1)
        else:
            pooled = x_tr.mean(dim=1)

        pooled = torch.cat([pooled, cond_emb], dim=1)
        mu = self.mu(pooled)
        logvar = self.logvar(pooled)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, cond_dim: int):
        super().__init__()
        self.cond_enc = CondEncoder(cond_dim, CFG.COND_HIDDEN)
        self.latent_proj = nn.Linear(CFG.LATENT_DIM + CFG.COND_HIDDEN, CFG.BASE_CH)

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

        self.out_seq = nn.Sequential(
            nn.Conv1d(CFG.BASE_CH * 2, CFG.BASE_CH, kernel_size=3, padding=1),
            nn.BatchNorm1d(CFG.BASE_CH),
            nn.SiLU(),
            ResidualBlock1D(CFG.BASE_CH, kernel_size=5, dropout=0.05),
            nn.Conv1d(CFG.BASE_CH, CFG.BASE_CH // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(CFG.BASE_CH // 2),
            nn.SiLU(),
            nn.Conv1d(CFG.BASE_CH // 2, 3, kernel_size=1),
        )

        self.ppm_head = nn.Sequential(
            nn.Linear(CFG.LATENT_DIM + CFG.COND_HIDDEN, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, cond, z, seq_len, mask_1d=None):
        cond_emb = self.cond_enc(cond)
        zc = torch.cat([z, cond_emb], dim=1)

        base = self.latent_proj(zc).unsqueeze(-1).repeat(1, 1, seq_len)
        x_cnn = self.stem(base)

        x_tr = x_cnn.transpose(1, 2)
        x_tr = self.pos_enc(x_tr)

        src_key_padding_mask = None
        if mask_1d is not None:
            src_key_padding_mask = ~mask_1d.bool()

        x_tr = self.transformer(x_tr, src_key_padding_mask=src_key_padding_mask)
        x_tr = x_tr.transpose(1, 2)

        seq_out = self.out_seq(torch.cat([x_cnn, x_tr], dim=1))
        ppm_out = self.ppm_head(zc).squeeze(1)

        if mask_1d is not None:
            seq_out = seq_out * mask_1d.unsqueeze(1).to(seq_out.dtype)

        return seq_out, ppm_out


class FullCVAE(nn.Module):
    def __init__(self, cond_dim: int):
        super().__init__()
        self.encoder = Encoder(cond_dim)
        self.decoder = Decoder(cond_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, target_seq, cond, mask_1d=None):
        mu, logvar = self.encoder(target_seq, cond, mask_1d=mask_1d)
        z = self.reparameterize(mu, logvar)
        seq_out, ppm_out = self.decoder(cond, z, target_seq.shape[-1], mask_1d=mask_1d)
        return seq_out, ppm_out, mu, logvar

    def generate(self, cond, seq_len, mask_1d=None):
        z = torch.randn(cond.size(0), CFG.LATENT_DIM, device=cond.device)
        return self.decoder(cond, z, seq_len, mask_1d=mask_1d)


# =========================================================
# LOSSES
# =========================================================
def masked_huber(pred, target, mask, beta=0.5):
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
    return masked_mean(loss, mask)


def seq_recon_loss(pred_seq, target_seq, mask):
    # чуть сильнее весим current
    time_loss = masked_huber(pred_seq[:, 0:1], target_seq[:, 0:1], mask)
    pot_loss = masked_huber(pred_seq[:, 1:2], target_seq[:, 1:2], mask)
    cur_loss = masked_huber(pred_seq[:, 2:3], target_seq[:, 2:3], mask)
    total = 0.75 * time_loss + 1.0 * pot_loss + 1.5 * cur_loss
    return total, {"time": time_loss, "potential": pot_loss, "current": cur_loss}


def corr_loss_current(pred_seq, target_seq, mask):
    pred = pred_seq[:, 2]
    target = target_seq[:, 2]
    mask = mask.squeeze(1)

    pred_mean = masked_mean(pred, mask, dim=1, keepdim=True)
    target_mean = masked_mean(target, mask, dim=1, keepdim=True)

    pred_c = (pred - pred_mean) * mask
    target_c = (target - target_mean) * mask

    pred_var = masked_mean(pred_c ** 2, mask, dim=1, keepdim=True)
    target_var = masked_mean(target_c ** 2, mask, dim=1, keepdim=True)

    cov = masked_mean(pred_c * target_c, mask, dim=1, keepdim=True)
    corr = cov / (torch.sqrt(pred_var + 1e-8) * torch.sqrt(target_var + 1e-8) + 1e-8)

    return (1.0 - corr.clamp(-1.0, 1.0)).mean()


def peak_loss_current(pred_seq, target_seq, lengths):
    pred_cur = pred_seq[:, 2]
    pred_pot = pred_seq[:, 1]
    true_cur = target_seq[:, 2]
    true_pot = target_seq[:, 1]

    losses = []
    for i in range(pred_cur.size(0)):
        L = int(lengths[i].item())

        pc = pred_cur[i, :L]
        pp = pred_pot[i, :L]
        tc = true_cur[i, :L]
        tp = true_pot[i, :L]

        idx_pmax = torch.argmax(pc)
        idx_tmax = torch.argmax(tc)
        idx_pmin = torch.argmin(pc)
        idx_tmin = torch.argmin(tc)

        loss = (
            F.smooth_l1_loss(pc[idx_pmax], tc[idx_tmax]) +
            F.smooth_l1_loss(pp[idx_pmax], tp[idx_tmax]) +
            F.smooth_l1_loss(pc[idx_pmin], tc[idx_tmin]) +
            F.smooth_l1_loss(pp[idx_pmin], tp[idx_tmin])
        )
        losses.append(loss)

    return torch.stack(losses).mean()


def area_loss_current(pred_seq, target_seq, lengths):
    pred_cur = pred_seq[:, 2]
    pred_pot = pred_seq[:, 1]
    true_cur = target_seq[:, 2]
    true_pot = target_seq[:, 1]

    losses = []
    for i in range(pred_cur.size(0)):
        L = int(lengths[i].item())

        pc = pred_cur[i, :L]
        pp = pred_pot[i, :L]
        tc = true_cur[i, :L]
        tp = true_pot[i, :L]

        pred_an = torch.trapz(torch.clamp(pc, min=0.0), pp)
        true_an = torch.trapz(torch.clamp(tc, min=0.0), tp)

        pred_ca = torch.trapz(torch.abs(torch.clamp(pc, max=0.0)), pp)
        true_ca = torch.trapz(torch.abs(torch.clamp(tc, max=0.0)), tp)

        losses.append(F.smooth_l1_loss(pred_an, true_an) + F.smooth_l1_loss(pred_ca, true_ca))

    return torch.stack(losses).mean()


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


def physics_loss_current(pred_seq, lengths):
    pred_cur = pred_seq[:, 2]
    pred_pot = pred_seq[:, 1]

    losses = []
    for i in range(pred_cur.size(0)):
        L = int(lengths[i].item())
        x = pred_cur[i, :L]
        pot = pred_pot[i, :L]

        if L < 4:
            losses.append(torch.tensor(0.0, device=pred_seq.device))
            continue

        d1 = x[1:] - x[:-1]
        d2 = d1[1:] - d1[:-1]

        tv = torch.abs(d1).mean()
        curv = torch.abs(d2).mean()
        extrema = count_extrema_penalty_1d(x)
        turn = turn_continuity_penalty_1d(x, pot)

        losses.append(
            CFG.W_TV * tv +
            CFG.W_CURV * curv +
            CFG.W_EXTREMA * extrema +
            CFG.W_TURN * turn
        )
    return torch.stack(losses).mean()


def time_monotonic_penalty(pred_seq, lengths):
    pred_time = pred_seq[:, 0]
    losses = []
    for i in range(pred_time.size(0)):
        L = int(lengths[i].item())
        t = pred_time[i, :L]
        dt = t[1:] - t[:-1]
        losses.append(F.relu(-dt).mean())
    return torch.stack(losses).mean()


def potential_smoothness_penalty(pred_seq, lengths):
    pred_pot = pred_seq[:, 1]
    losses = []
    for i in range(pred_pot.size(0)):
        L = int(lengths[i].item())
        p = pred_pot[i, :L]
        if L < 3:
            losses.append(torch.tensor(0.0, device=pred_seq.device))
            continue
        d2 = p[2:] - 2 * p[1:-1] + p[:-2]
        losses.append(torch.abs(d2).mean())
    return torch.stack(losses).mean()


def kl_loss(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def total_loss(pred_seq, target_seq, pred_ppm, target_ppm, mask, lengths, mu, logvar):
    seq_loss, seq_parts = seq_recon_loss(pred_seq, target_seq, mask)
    ppm_loss = F.smooth_l1_loss(pred_ppm, target_ppm, beta=0.5)
    curr_corr = corr_loss_current(pred_seq, target_seq, mask)
    curr_peak = peak_loss_current(pred_seq, target_seq, lengths)
    curr_area = area_loss_current(pred_seq, target_seq, lengths)
    curr_phys = physics_loss_current(pred_seq, lengths)
    time_mono = time_monotonic_penalty(pred_seq, lengths)
    pot_smooth = potential_smoothness_penalty(pred_seq, lengths)
    kl = kl_loss(mu, logvar)

    total = (
        CFG.W_SEQ * seq_loss +
        CFG.W_PPM * ppm_loss +
        CFG.W_CURR_CORR * curr_corr +
        CFG.W_CURR_PEAK * curr_peak +
        CFG.W_CURR_AREA * curr_area +
        CFG.W_CURR_PHYS * curr_phys +
        CFG.W_TIME_MONO * time_mono +
        CFG.W_POT_SMOOTH * pot_smooth +
        CFG.W_KL * kl
    )

    parts = {
        "seq": seq_loss,
        "ppm": ppm_loss,
        "curr_corr": curr_corr,
        "curr_peak": curr_peak,
        "curr_area": curr_area,
        "curr_phys": curr_phys,
        "time_mono": time_mono,
        "pot_smooth": pot_smooth,
        "kl": kl,
        **seq_parts,
    }
    return total, parts


# =========================================================
# TRAIN / EVAL
# =========================================================
@torch.no_grad()
def evaluate_fast(model, loader, dataset):
    model.eval()

    losses = []
    ppm_maes = []

    time_maes, pot_maes, cur_maes = [], [], []
    time_corrs, pot_corrs, cur_corrs = [], [], []

    for batch in loader:
        target_seq = batch["target_seq"].to(DEVICE, non_blocking=True)
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask = batch["mask"].to(DEVICE, non_blocking=True)
        lengths = batch["lengths"].to(DEVICE, non_blocking=True)
        target_ppm = batch["ppm_norm"].to(DEVICE, non_blocking=True)

        mask_1d = mask.squeeze(1)

        pred_seq, pred_ppm, mu, logvar = model(target_seq, cond, mask_1d=mask_1d)
        loss, _ = total_loss(pred_seq, target_seq, pred_ppm, target_ppm, mask, lengths, mu, logvar)
        losses.append(float(loss.item()))

        pred_seq_np = pred_seq.detach().cpu().numpy()
        target_seq_np = target_seq.detach().cpu().numpy()
        lengths_np = lengths.detach().cpu().numpy()

        pred_ppm_np = pred_ppm.detach().cpu().numpy() * dataset.ppm_std + dataset.ppm_mean
        true_ppm_np = target_ppm.detach().cpu().numpy() * dataset.ppm_std + dataset.ppm_mean
        ppm_maes.extend(np.abs(pred_ppm_np - true_ppm_np).tolist())

        for p, t, L in zip(pred_seq_np, target_seq_np, lengths_np):
            p = p[:, :L]
            t = t[:, :L]

            p[0] = p[0] * dataset.seq_std[0] + dataset.seq_mean[0]
            p[1] = p[1] * dataset.seq_std[1] + dataset.seq_mean[1]
            p[2] = p[2] * dataset.seq_std[2] + dataset.seq_mean[2]

            t[0] = t[0] * dataset.seq_std[0] + dataset.seq_mean[0]
            t[1] = t[1] * dataset.seq_std[1] + dataset.seq_mean[1]
            t[2] = t[2] * dataset.seq_std[2] + dataset.seq_mean[2]

            time_maes.append(float(np.mean(np.abs(p[0] - t[0]))))
            pot_maes.append(float(np.mean(np.abs(p[1] - t[1]))))
            cur_maes.append(float(np.mean(np.abs(p[2] - t[2]))))

            time_corrs.append(float(safe_corr(p[0], t[0])))
            pot_corrs.append(float(safe_corr(p[1], t[1])))
            cur_corrs.append(float(safe_corr(p[2], t[2])))

    return {
        "loss": float(np.mean(losses)) if losses else np.nan,
        "ppm_mae": float(np.mean(ppm_maes)) if ppm_maes else np.nan,
        "time_mae": float(np.mean(time_maes)) if time_maes else np.nan,
        "potential_mae": float(np.mean(pot_maes)) if pot_maes else np.nan,
        "current_mae": float(np.mean(cur_maes)) if cur_maes else np.nan,
        "time_corr": float(np.mean(time_corrs)) if time_corrs else np.nan,
        "potential_corr": float(np.mean(pot_corrs)) if pot_corrs else np.nan,
        "current_corr": float(np.mean(cur_corrs)) if cur_corrs else np.nan,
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


def train_model(train_ds, val_ds, cond_dim):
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

    model = FullCVAE(cond_dim).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=(CFG.AMP and DEVICE.type == "cuda"))

    best_val = float("inf")
    best_curr_corr = -float("inf")
    best_state = None
    bad_epochs = 0

    history = {
        "train_loss": [],
        "valid_loss": [],
        "valid_ppm_mae": [],
        "valid_time_mae": [],
        "valid_potential_mae": [],
        "valid_current_mae": [],
        "valid_current_corr": [],
    }

    for epoch in range(1, CFG.EPOCHS + 1):
        model.train()
        epoch_losses = []

        for batch in train_loader:
            target_seq = batch["target_seq"].to(DEVICE, non_blocking=True)
            cond = batch["cond"].to(DEVICE, non_blocking=True)
            mask = batch["mask"].to(DEVICE, non_blocking=True)
            lengths = batch["lengths"].to(DEVICE, non_blocking=True)
            target_ppm = batch["ppm_norm"].to(DEVICE, non_blocking=True)

            mask_1d = mask.squeeze(1)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(CFG.AMP and DEVICE.type == "cuda")):
                pred_seq, pred_ppm, mu, logvar = model(target_seq, cond, mask_1d=mask_1d)
                loss, _ = total_loss(pred_seq, target_seq, pred_ppm, target_ppm, mask, lengths, mu, logvar)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(float(loss.item()))

        train_loss = float(np.mean(epoch_losses))
        val_metrics = evaluate_fast(model, val_loader, val_ds)

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(val_metrics["loss"])
        history["valid_ppm_mae"].append(val_metrics["ppm_mae"])
        history["valid_time_mae"].append(val_metrics["time_mae"])
        history["valid_potential_mae"].append(val_metrics["potential_mae"])
        history["valid_current_mae"].append(val_metrics["current_mae"])
        history["valid_current_corr"].append(val_metrics["current_corr"])

        print(
            f"[FULL4-CVAE] Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"valid_loss={val_metrics['loss']:.6f} "
            f"ppm_MAE={val_metrics['ppm_mae']:.6f} "
            f"time_MAE={val_metrics['time_mae']:.6f} "
            f"pot_MAE={val_metrics['potential_mae']:.6f} "
            f"cur_MAE={val_metrics['current_mae']:.6f} "
            f"cur_CORR={val_metrics['current_corr']:.6f}"
        )

        improved = (
            (val_metrics["loss"] < best_val - 1e-8) or
            (abs(val_metrics["loss"] - best_val) < 1e-8 and val_metrics["current_corr"] > best_curr_corr)
        )

        if improved:
            best_val = val_metrics["loss"]
            best_curr_corr = val_metrics["current_corr"]
            best_state = {
                "model": model.state_dict(),
                "history": history,
                "cond_dim": cond_dim,
            }
            torch.save(best_state, CFG.WEIGHTS_DIR / "best_full4_cvae.pth")
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= CFG.PATIENCE:
            print(f"[FULL4-CVAE] Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state["model"])

    torch.save(
        {"model": model.state_dict(), "history": history, "cond_dim": cond_dim},
        CFG.WEIGHTS_DIR / "last_full4_cvae.pth"
    )

    return model, history


# =========================================================
# GENERATION / METRICS
# =========================================================
@torch.no_grad()
def generate_one(model, cond, seq_len, mask_1d):
    return model.generate(cond, seq_len, mask_1d=mask_1d)


@torch.no_grad()
def save_real_vs_generated_plots(model, dataset, split_name="test", n_samples=5):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    for i, batch in enumerate(loader):
        if i >= n_samples:
            break

        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask_1d = batch["mask"].to(DEVICE, non_blocking=True).squeeze(1)
        L = int(batch["lengths"][0].item())

        real_time = batch["raw_seq"][0, 0, :L].cpu().numpy()
        real_pot = batch["raw_seq"][0, 1, :L].cpu().numpy()
        real_cur = batch["raw_seq"][0, 2, :L].cpu().numpy()
        real_ppm = float(batch["ppm"][0].item())

        preds = []
        pred_ppms = []
        for _ in range(3):
            pred_seq, pred_ppm = generate_one(model, cond, batch["target_seq"].shape[-1], mask_1d)
            pred_seq = pred_seq[0, :, :L].detach().cpu().numpy()
            pred_seq[0] = pred_seq[0] * dataset.seq_std[0] + dataset.seq_mean[0]
            pred_seq[1] = pred_seq[1] * dataset.seq_std[1] + dataset.seq_mean[1]
            pred_seq[2] = pred_seq[2] * dataset.seq_std[2] + dataset.seq_mean[2]
            pred_ppm = float(pred_ppm[0].detach().cpu().item() * dataset.ppm_std + dataset.ppm_mean)
            preds.append(pred_seq)
            pred_ppms.append(pred_ppm)

        fig, axes = plt.subplots(3, 1, figsize=(10, 12))

        axes[0].plot(real_time, label="Real time_s", linewidth=2.5)
        for j, pred in enumerate(preds):
            axes[0].plot(pred[0], alpha=0.8, label=f"Generated {j+1}")
        axes[0].set_title("time_s")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(real_pot, label="Real potential_v", linewidth=2.5)
        for j, pred in enumerate(preds):
            axes[1].plot(pred[1], alpha=0.8, label=f"Generated {j+1}")
        axes[1].set_title("potential_v")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

        axes[2].plot(real_cur, label="Real current_a", linewidth=2.5)
        for j, pred in enumerate(preds):
            axes[2].plot(pred[2], alpha=0.8, label=f"Generated {j+1} | ppm={pred_ppms[j]:.2f}")
        axes[2].set_title(f"current_a | real ppm={real_ppm:.2f}")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()

        plt.tight_layout()
        plt.savefig(CFG.PLOTS_DIR / f"real_vs_generated_{split_name}_{i}.png", dpi=180)
        plt.close()


@torch.no_grad()
def evaluate_full_dataset(model, dataset, split_name="test"):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    rows = []

    for i, batch in enumerate(loader):
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask_1d = batch["mask"].to(DEVICE, non_blocking=True).squeeze(1)
        L = int(batch["lengths"][0].item())

        pred_seq, pred_ppm = generate_one(model, cond, batch["target_seq"].shape[-1], mask_1d)
        pred_seq = pred_seq[0, :, :L].detach().cpu().numpy()
        pred_ppm = float(pred_ppm[0].detach().cpu().item() * dataset.ppm_std + dataset.ppm_mean)

        pred_seq[0] = pred_seq[0] * dataset.seq_std[0] + dataset.seq_mean[0]
        pred_seq[1] = pred_seq[1] * dataset.seq_std[1] + dataset.seq_mean[1]
        pred_seq[2] = pred_seq[2] * dataset.seq_std[2] + dataset.seq_mean[2]

        real_time = batch["raw_seq"][0, 0, :L].cpu().numpy()
        real_pot = batch["raw_seq"][0, 1, :L].cpu().numpy()
        real_cur = batch["raw_seq"][0, 2, :L].cpu().numpy()
        real_ppm = float(batch["ppm"][0].item())

        rows.append({
            "idx": i,
            "file_name": batch["file_names"][0],
            "split": split_name,

            "ppm_true": real_ppm,
            "ppm_pred": pred_ppm,
            "ppm_abs_err": abs(real_ppm - pred_ppm),

            "time_mae": float(np.mean(np.abs(real_time - pred_seq[0]))),
            "potential_mae": float(np.mean(np.abs(real_pot - pred_seq[1]))),
            "current_mae": float(np.mean(np.abs(real_cur - pred_seq[2]))),

            "time_corr": float(safe_corr(real_time, pred_seq[0])),
            "potential_corr": float(safe_corr(real_pot, pred_seq[1])),
            "current_corr": float(safe_corr(real_cur, pred_seq[2])),

            "current_dtw": float(dtw_distance(real_cur, pred_seq[2])),
        })

    df = pd.DataFrame(rows)
    df.to_csv(CFG.METRICS_DIR / f"per_sample_metrics_{split_name}.csv", index=False)

    summary = {
        "ppm_mae_mean": float(df["ppm_abs_err"].mean()),
        "time_mae_mean": float(df["time_mae"].mean()),
        "potential_mae_mean": float(df["potential_mae"].mean()),
        "current_mae_mean": float(df["current_mae"].mean()),
        "time_corr_mean": float(df["time_corr"].mean()),
        "potential_corr_mean": float(df["potential_corr"].mean()),
        "current_corr_mean": float(df["current_corr"].mean()),
        "current_dtw_mean": float(df["current_dtw"].mean()),
    }

    with open(CFG.METRICS_DIR / f"summary_metrics_{split_name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return df, summary


@torch.no_grad()
def save_generated_csv(model, dataset, split_name="test"):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    rows = []

    for i, batch in enumerate(loader):
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask_1d = batch["mask"].to(DEVICE, non_blocking=True).squeeze(1)
        L = int(batch["lengths"][0].item())

        pred_seq, pred_ppm = generate_one(model, cond, batch["target_seq"].shape[-1], mask_1d)
        pred_seq = pred_seq[0, :, :L].detach().cpu().numpy()
        pred_ppm = float(pred_ppm[0].detach().cpu().item() * dataset.ppm_std + dataset.ppm_mean)

        pred_seq[0] = pred_seq[0] * dataset.seq_std[0] + dataset.seq_mean[0]
        pred_seq[1] = pred_seq[1] * dataset.seq_std[1] + dataset.seq_mean[1]
        pred_seq[2] = pred_seq[2] * dataset.seq_std[2] + dataset.seq_mean[2]

        for j in range(L):
            rows.append({
                "sample_idx": i,
                "file_name": batch["file_names"][0],
                "split": split_name,
                "point_idx": j,

                "real_time_s": float(batch["raw_seq"][0, 0, j].item()),
                "real_potential_v": float(batch["raw_seq"][0, 1, j].item()),
                "real_current_a": float(batch["raw_seq"][0, 2, j].item()),

                "generated_time_s": float(pred_seq[0, j]),
                "generated_potential_v": float(pred_seq[1, j]),
                "generated_current_a": float(pred_seq[2, j]),

                "real_ppm": float(batch["ppm"][0].item()),
                "generated_ppm": float(pred_ppm),
            })

    pd.DataFrame(rows).to_csv(CFG.GENERATED_DIR / f"generated_vs_real_{split_name}.csv", index=False)


# =========================================================
# SYNTHETIC DATASET
# =========================================================
@torch.no_grad()
def generate_synthetic_train_samples(model, train_ds, train_curves):
    loader = DataLoader(train_ds, batch_size=1, shuffle=False, collate_fn=collate_fn_curves)
    synthetic_samples = []

    for i, batch in enumerate(loader):
        cond = batch["cond"].to(DEVICE, non_blocking=True)
        mask_1d = batch["mask"].to(DEVICE, non_blocking=True).squeeze(1)
        L = int(batch["lengths"][0].item())
        src_curve = train_curves[i]

        for k in range(CFG.SYNTH_PER_REAL):
            pred_seq, pred_ppm = generate_one(model, cond, batch["target_seq"].shape[-1], mask_1d)
            pred_seq = pred_seq[0, :, :L].detach().cpu().numpy()
            pred_ppm = float(pred_ppm[0].detach().cpu().item() * train_ds.ppm_std + train_ds.ppm_mean)

            pred_seq[0] = pred_seq[0] * train_ds.seq_std[0] + train_ds.seq_mean[0]
            pred_seq[1] = pred_seq[1] * train_ds.seq_std[1] + train_ds.seq_mean[1]
            pred_seq[2] = pred_seq[2] * train_ds.seq_std[2] + train_ds.seq_mean[2]

            synthetic_samples.append({
                "sample_idx": i,
                "synthetic_id": f"synthetic_{i}_{k}",
                "file_name": f"synthetic_{i}_{k}_{src_curve['file_name']}",
                "source_file_name": src_curve["file_name"],
                "split": "train_synthetic",
                "point_idx": np.arange(L, dtype=np.int64),
                "time_s": pred_seq[0].astype(np.float32),
                "potential_v": pred_seq[1].astype(np.float32),
                "current_a": pred_seq[2].astype(np.float32),
                "ppm": float(pred_ppm),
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
                "current_a": float(s["current_a"][j]),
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
    print("3. Build datasets")
    print("=" * 80)
    cond_scaler = StandardScaler()

    train_ds = CurveDataset(train_curves, cond_scaler=cond_scaler, fit_scaler=True)
    val_ds = CurveDataset(
        val_curves,
        cond_scaler=train_ds.cond_scaler,
        fit_scaler=False,
        seq_mean=train_ds.seq_mean,
        seq_std=train_ds.seq_std,
        ppm_mean=train_ds.ppm_mean,
        ppm_std=train_ds.ppm_std,
    )
    test_ds = CurveDataset(
        test_curves,
        cond_scaler=train_ds.cond_scaler,
        fit_scaler=False,
        seq_mean=train_ds.seq_mean,
        seq_std=train_ds.seq_std,
        ppm_mean=train_ds.ppm_mean,
        ppm_std=train_ds.ppm_std,
    )

    cond_dim = train_ds.cond_scaled.shape[1]

    training_info = {
        "model_type": "Full4_CVAE",
        "epochs": CFG.EPOCHS,
        "patience": CFG.PATIENCE,
        "batch_size": CFG.BATCH_SIZE,
        "optimizer": "AdamW",
        "lr": CFG.LR,
        "weight_decay": CFG.WEIGHT_DECAY,
        "grad_clip": CFG.GRAD_CLIP,
        "latent_dim": CFG.LATENT_DIM,
        "device": str(DEVICE),
        "gpu_count": N_GPUS,
        "seed": CFG.SEED,
        "condition_columns": cond_cols,
        "ppm_in_condition": False,
        "predict_targets": ["time_s", "potential_v", "current_a", "ppm"],
    }
    with open(CFG.OUTPUT_DIR / "training_info.json", "w", encoding="utf-8") as f:
        json.dump(training_info, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("4. Train FULL-4 CVAE")
    print("=" * 80)
    model, history = train_model(train_ds, val_ds, cond_dim)

    print("=" * 80)
    print("5. Save training curves")
    print("=" * 80)
    plot_training_curves(history, CFG.PLOTS_DIR / "training_curves.png", title="FULL-4 CVAE training curves")

    print("=" * 80)
    print("6. Evaluate on TEST once")
    print("=" * 80)
    test_df, test_summary = evaluate_full_dataset(model, test_ds, split_name="test")

    print("Test summary:")
    for k, v in test_summary.items():
        print(f"{k}: {v:.6f}")

    print("=" * 80)
    print("7. Save plots and generated signals")
    print("=" * 80)
    save_real_vs_generated_plots(model, test_ds, split_name="test", n_samples=5)
    save_generated_csv(model, test_ds, split_name="test")

    print("=" * 80)
    print("8. Create real and synthetic datasets")
    print("=" * 80)
    real_train_df = flatten_real_curves(train_curves, "train_real")
    real_val_df = flatten_real_curves(val_curves, "val_real")
    real_test_df = flatten_real_curves(test_curves, "test_real")

    synthetic_train_samples = generate_synthetic_train_samples(model, train_ds, train_curves)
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


    print("=" * 80)
    print("9. Zip output directory")
    print("=" * 80)
    zip_path = zip_output_dir(CFG.OUTPUT_DIR)
    print("ZIP saved to:", zip_path.resolve())

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
