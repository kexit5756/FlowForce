import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        if t.dim() > 1:
            t = t.reshape(t.shape[0], -1)[:, 0]
        half_dim = self.dim // 2
        device = t.device
        dtype = t.dtype
        freq = torch.exp(
            torch.arange(half_dim, device=device, dtype=dtype)
            * (-math.log(10000.0) / max(half_dim - 1, 1))
        )
        angles = t[:, None] * freq[None, :]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = F.silu(self.fc1(x))
        x = self.fc2(x)
        return residual + x


class PressureDenoiser(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_blocks):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = F.silu(self.input_proj(x))
        for block in self.blocks:
            x = block(x)
        x = self.output_proj(self.output_norm(x))
        return x
