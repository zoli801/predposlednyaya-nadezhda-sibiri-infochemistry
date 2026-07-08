# =========================================================
# PART 1: MODEL ARCHITECTURE ONLY
# =========================================================
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim=None, keepdim=False):
    mask = mask.to(x.dtype)
    if dim is None:
        return (x * mask).sum() / mask.sum().clamp_min(1.0)
    return (x * mask).sum(dim=dim, keepdim=keepdim) / mask.sum(dim=dim, keepdim=keepdim).clamp_min(1.0)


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
    def __init__(
        self,
        cond_dim: int,
        base_ch: int = 64,
        noise_dim: int = 64,
        cond_hidden: int = 64,
        nhead: int = 8,
        ff_dim: int = 256,
        num_transformer_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.noise_dim = noise_dim

        self.cond_enc = CondEncoder(cond_dim, cond_hidden)
        self.grid_proj = nn.Conv1d(2, base_ch, kernel_size=7, padding=3)
        self.noise_proj = nn.Linear(noise_dim + cond_hidden, base_ch)

        self.stem = nn.Sequential(
            ResidualBlock1D(base_ch, kernel_size=7, dropout=0.05),
            ResidualBlock1D(base_ch, kernel_size=5, dropout=0.05),
            ResidualBlock1D(base_ch, kernel_size=3, dropout=0.05),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=base_ch,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.pos_enc = PositionalEncoding(base_ch)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_transformer_layers)

        self.fuse = nn.Sequential(
            nn.Conv1d(base_ch * 2, base_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(base_ch),
            nn.SiLU(),
            ResidualBlock1D(base_ch, kernel_size=5, dropout=0.05),
            nn.Conv1d(base_ch, base_ch // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(base_ch // 2),
            nn.SiLU(),
            nn.Conv1d(base_ch // 2, 1, kernel_size=1),
        )

    def forward(self, grid, cond, z, mask_1d=None):
        _, _, seq_len = grid.shape
        cond_emb = self.cond_enc(cond)
        nz = self.noise_proj(torch.cat([z, cond_emb], dim=1)).unsqueeze(-1).repeat(1, 1, seq_len)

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

    def generate(self, grid, cond, mask_1d=None):
        z = torch.randn(grid.size(0), self.noise_dim, device=grid.device)
        return self.forward(grid, cond, z, mask_1d=mask_1d)


class Discriminator(nn.Module):
    def __init__(
        self,
        cond_dim: int,
        base_ch: int = 64,
        cond_hidden: int = 64,
    ):
        super().__init__()
        self.cond_enc = CondEncoder(cond_dim, cond_hidden)

        self.in_conv = spectral_norm(nn.Conv1d(3, base_ch, kernel_size=7, padding=3))

        self.blocks = nn.ModuleList([
            nn.Sequential(
                spectral_norm(nn.Conv1d(base_ch, base_ch * 2, kernel_size=5, stride=2, padding=2)),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                spectral_norm(nn.Conv1d(base_ch * 2, base_ch * 4, kernel_size=5, stride=2, padding=2)),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                spectral_norm(nn.Conv1d(base_ch * 4, base_ch * 4, kernel_size=3, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ),
            nn.Sequential(
                spectral_norm(nn.Conv1d(base_ch * 4, base_ch * 4, kernel_size=3, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ),
        ])

        self.cond_proj = nn.Linear(cond_hidden, base_ch * 4)
        self.head = spectral_norm(nn.Conv1d(base_ch * 4, 1, kernel_size=3, padding=1))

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


class ElectroGAN(nn.Module):
    def __init__(
        self,
        cond_dim: int,
        base_ch: int = 64,
        noise_dim: int = 64,
        cond_hidden: int = 64,
        nhead: int = 8,
        ff_dim: int = 256,
        num_transformer_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.generator = Generator(
            cond_dim=cond_dim,
            base_ch=base_ch,
            noise_dim=noise_dim,
            cond_hidden=cond_hidden,
            nhead=nhead,
            ff_dim=ff_dim,
            num_transformer_layers=num_transformer_layers,
            dropout=dropout,
        )
        self.discriminator = Discriminator(
            cond_dim=cond_dim,
            base_ch=base_ch,
            cond_hidden=cond_hidden,
        )

    def generate(self, grid, cond, mask_1d=None):
        return self.generator.generate(grid, cond, mask_1d=mask_1d)
