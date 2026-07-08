import math
import torch
import torch.nn as nn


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
    def __init__(
        self,
        cond_dim: int,
        base_ch: int = 64,
        latent_dim: int = 64,
        cond_hidden: int = 64,
        nhead: int = 8,
        ff_dim: int = 256,
        num_transformer_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cond_enc = CondEncoder(cond_dim, cond_hidden)
        self.grid_proj = nn.Conv1d(3, base_ch, kernel_size=7, padding=3)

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

        self.mu = nn.Linear(base_ch + cond_hidden, latent_dim)
        self.logvar = nn.Linear(base_ch + cond_hidden, latent_dim)

    def forward(self, grid_and_current, cond, mask_1d=None):
        cond_emb = self.cond_enc(cond)

        x = self.grid_proj(grid_and_current)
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
    def __init__(
        self,
        cond_dim: int,
        base_ch: int = 64,
        latent_dim: int = 64,
        cond_hidden: int = 64,
        nhead: int = 8,
        ff_dim: int = 256,
        num_transformer_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cond_enc = CondEncoder(cond_dim, cond_hidden)
        self.grid_proj = nn.Conv1d(2, base_ch, kernel_size=7, padding=3)
        self.latent_proj = nn.Linear(latent_dim + cond_hidden, base_ch)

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
        zc = self.latent_proj(torch.cat([z, cond_emb], dim=1)).unsqueeze(-1).repeat(1, 1, seq_len)

        x = self.grid_proj(grid) + zc
        x_cnn = self.stem(x)

        x_tr = x_cnn.transpose(1, 2)
        x_tr = self.pos_enc(x_tr)

        src_key_padding_mask = None
        if mask_1d is not None:
            src_key_padding_mask = ~mask_1d.bool()

        x_tr = self.transformer(x_tr, src_key_padding_mask=src_key_padding_mask)
        x_tr = x_tr.transpose(1, 2)

        out = self.fuse(torch.cat([x_cnn, x_tr], dim=1))

        if mask_1d is not None:
            out = out * mask_1d.unsqueeze(1).to(out.dtype)

        return out


class CVAE(nn.Module):
    def __init__(
        self,
        cond_dim: int,
        base_ch: int = 64,
        latent_dim: int = 64,
        cond_hidden: int = 64,
        nhead: int = 8,
        ff_dim: int = 256,
        num_transformer_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder = Encoder(
            cond_dim=cond_dim,
            base_ch=base_ch,
            latent_dim=latent_dim,
            cond_hidden=cond_hidden,
            nhead=nhead,
            ff_dim=ff_dim,
            num_transformer_layers=num_transformer_layers,
            dropout=dropout,
        )
        self.decoder = Decoder(
            cond_dim=cond_dim,
            base_ch=base_ch,
            latent_dim=latent_dim,
            cond_hidden=cond_hidden,
            nhead=nhead,
            ff_dim=ff_dim,
            num_transformer_layers=num_transformer_layers,
            dropout=dropout,
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, grid, target, cond, mask_1d=None):
        enc_in = torch.cat([grid, target], dim=1)
        mu, logvar = self.encoder(enc_in, cond, mask_1d=mask_1d)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(grid, cond, z, mask_1d=mask_1d)
        return recon, mu, logvar

    def generate(self, grid, cond, mask_1d=None):
        z = torch.randn(grid.size(0), self.latent_dim, device=grid.device)
        return self.decoder(grid, cond, z, mask_1d=mask_1d)
