"""PyTorch architectures for pooled walk-forward DL training.

All architectures take (x_seq: (B,T,F), asset_id: (B,)) and return (B,) regression
predictions of the 5d return target.  Each uses an asset embedding so the same
model parameters can be shared across the 22-asset universe (pooled training).
"""
from __future__ import annotations
import torch
from torch import nn


# =============================================================================
# Transformer (full sequence attention with mean pooling)
# =============================================================================
class PooledTransformer(nn.Module):
    def __init__(self, n_features, n_assets, lookback=30,
                 d_model=64, n_heads=4, n_layers=2, dropout=0.20):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_embed  = nn.Parameter(torch.zeros(1, lookback, d_model))
        self.norm       = nn.LayerNorm(d_model)
        self.input_drop = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.asset_emb = nn.Embedding(n_assets, d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

    def forward(self, x_seq, asset_id):
        x = self.input_proj(x_seq) + self.pos_embed
        x = self.input_drop(self.norm(x))
        x = self.encoder(x)
        x = x.mean(dim=1)
        a = self.asset_emb(asset_id)
        return self.head(torch.cat([x, a], dim=1)).squeeze(-1)


# =============================================================================
# PatchTST (patches + asset CLS token)
# =============================================================================
class PooledPatchTST(nn.Module):
    def __init__(self, n_features, n_assets, lookback=30, patch_len=5, stride=5,
                 d_model=64, n_heads=4, n_layers=2, dropout=0.20):
        super().__init__()
        starts = list(range(0, lookback - patch_len + 1, stride))
        if not starts:
            raise ValueError("lookback/patch_len/stride incompatible")
        self.starts = starts
        self.patch_len = patch_len
        self.n_patches = len(starts)
        self.patch_proj = nn.Linear(n_features * patch_len, d_model)
        self.pos_embed  = nn.Parameter(torch.zeros(1, self.n_patches + 1, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.asset_emb = nn.Embedding(n_assets, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

    def forward(self, x_seq, asset_id):
        B = x_seq.size(0)
        patches = [x_seq[:, s:s + self.patch_len, :].reshape(B, -1) for s in self.starts]
        tokens = torch.stack(patches, dim=1)
        h = self.patch_proj(tokens)
        cls = self.asset_emb(asset_id).unsqueeze(1)
        h = torch.cat([cls, h], dim=1)
        h = self.drop(self.norm(h + self.pos_embed))
        h = self.encoder(h)
        return self.head(h[:, 0]).squeeze(-1)


# =============================================================================
# TFT (simplified pooled: variable selection + LSTM + self-attention)
# =============================================================================
class PooledTFT(nn.Module):
    def __init__(self, n_features, n_assets, lookback=30,
                 d_model=64, n_heads=4, dropout=0.20):
        super().__init__()
        self.var_select = nn.Sequential(
            nn.Linear(n_features, n_features * 2), nn.ELU(),
            nn.Dropout(dropout), nn.Linear(n_features * 2, n_features),
        )
        self.input_proj = nn.Linear(n_features, d_model)
        self.asset_emb  = nn.Embedding(n_assets, d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=1, batch_first=True)
        self.norm_lstm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_attn = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(4 * d_model, d_model),
        )
        self.norm_ff = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, 1),
        )

    def forward(self, x_seq, asset_id):
        gate = torch.softmax(self.var_select(x_seq), dim=-1)
        x_gated = x_seq * gate
        h = self.input_proj(x_gated)
        a_emb = self.asset_emb(asset_id).unsqueeze(1)
        h = h + a_emb
        lstm_out, _ = self.lstm(h)
        h = self.norm_lstm(lstm_out + h)
        attn_out, _ = self.attn(h, h, h)
        h = self.norm_attn(h + attn_out)
        ff_out = self.ff(h)
        h = self.norm_ff(h + ff_out)
        h_pool = h.mean(dim=1)
        return self.head(torch.cat([h_pool, a_emb.squeeze(1)], dim=-1)).squeeze(-1)


# =============================================================================
# LSTM (recurrent baseline)
# =============================================================================
class PooledLSTM(nn.Module):
    def __init__(self, n_features, n_assets, lookback=30,
                 d_model=128, n_layers=2, dropout=0.25):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.asset_emb = nn.Embedding(n_assets, d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers=n_layers,
                             batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, 1),
        )

    def forward(self, x_seq, asset_id):
        h = self.input_proj(x_seq)
        a_emb = self.asset_emb(asset_id).unsqueeze(1)
        h = h + a_emb
        lstm_out, _ = self.lstm(h)
        h = self.norm(lstm_out[:, -1])
        return self.head(torch.cat([h, a_emb.squeeze(1)], dim=-1)).squeeze(-1)


# =============================================================================
# CNN1D (stacked 1D convolution with global avg pool)
# =============================================================================
class PooledCNN1D(nn.Module):
    def __init__(self, n_features, n_assets, lookback=30,
                 d_model=128, dropout=0.25):
        super().__init__()
        self.asset_emb = nn.Embedding(n_assets, d_model)
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, d_model // 2, kernel_size=3, padding=1),
            nn.GELU(), nn.BatchNorm1d(d_model // 2), nn.Dropout(dropout),
            nn.Conv1d(d_model // 2, d_model, kernel_size=5, padding=2),
            nn.GELU(), nn.BatchNorm1d(d_model), nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(), nn.BatchNorm1d(d_model),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, 1),
        )

    def forward(self, x_seq, asset_id):
        h = x_seq.transpose(1, 2)
        h = self.conv(h)
        h = h.mean(dim=-1)
        return self.head(torch.cat([h, self.asset_emb(asset_id)], dim=-1)).squeeze(-1)


# =============================================================================
# MLP (time-aggregated tabular; 3 statistics per feature)
# =============================================================================
class PooledMLP(nn.Module):
    def __init__(self, n_features, n_assets, lookback=30,
                 d_model=128, dropout=0.25):
        super().__init__()
        self.asset_emb = nn.Embedding(n_assets, d_model)
        in_dim = 3 * n_features
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model), nn.GELU(),
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.LayerNorm(d_model), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, 1),
        )

    def forward(self, x_seq, asset_id):
        mean_x = x_seq.mean(dim=1)
        std_x  = x_seq.std(dim=1)
        last_x = x_seq[:, -1, :]
        feat = torch.cat([mean_x, std_x, last_x], dim=-1)
        h = self.mlp(feat)
        return self.head(torch.cat([h, self.asset_emb(asset_id)], dim=-1)).squeeze(-1)


# =============================================================================
# Registry — maps model name -> (factory, default hyperparameters)
# Each factory takes (n_features, n_assets, **kwargs) and returns the module.
# =============================================================================
def get_arch_factory(arch: str):
    """Return (model_class, default_kwargs) for a given architecture name."""
    arch = arch.lower()
    if arch == "transformer":
        return PooledTransformer
    if arch == "patchtst":
        return PooledPatchTST
    if arch == "tft":
        return PooledTFT
    if arch == "lstm":
        return PooledLSTM
    if arch == "cnn1d":
        return PooledCNN1D
    if arch == "mlp":
        return PooledMLP
    raise ValueError(f"unknown architecture: {arch}")
