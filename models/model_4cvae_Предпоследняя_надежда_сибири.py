import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CFG:
    BASE_CH = 96
    LATENT_DIM = 96
    COND_HIDDEN = 64
    NHEAD = 8
    NUM_TRANSFORMER_LAYERS = 3
    FF_DIM = 320
    DROPOUT = 0.1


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
