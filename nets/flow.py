import torch
import torch.nn as nn

from .denoiser import SinusoidalTimeEmbedding, PressureDenoiser
from .cond_encoder import ConditionalEMGBackbone


class ConditionalIMeanFlowModel(nn.Module):
    def __init__(self, args, cond_dim=256, time_dim=64, hidden_dim=512, num_blocks=4):
        super().__init__()
        self.num_forces = args.num_forces
        self.num_frames = args.num_frames
        self.force_dim = self.num_forces * self.num_frames
        self.backbone = ConditionalEMGBackbone(args, cond_dim=cond_dim)
        self.t_embed = SinusoidalTimeEmbedding(time_dim)
        self.h_embed = SinusoidalTimeEmbedding(time_dim)
        self.denoiser = PressureDenoiser(
            self.force_dim + self.backbone.out_dim + 2 * time_dim,
            hidden_dim,
            2 * self.force_dim,
            num_blocks,
        )

    def forward(self, emg, z_t, t, r):
        cond = self.backbone.encode_condition(emg)
        # 式 (3) 区间长度 h 与 t 分别编码，双头按 u（区间平均）、v（瞬时）返回。
        h = t - r
        z_flat = z_t.reshape(z_t.shape[0], -1)
        x = torch.cat([z_flat, cond, self.t_embed(t), self.h_embed(h)], dim=1)
        out = self.denoiser(x).view(z_t.shape[0], 2, self.num_forces, self.num_frames)
        return out[:, 0], out[:, 1]


def build_model(args, cond_mode: str):
    """Supports ``emg_only`` (sEMG), ``emg_angles`` (sEMG + MANUS angles), and
    ``emg_3d`` (sEMG + 3D heatmap). ``cond_mode`` is threaded into the backbone,
    which selects the conditioning encoders; the denoiser is unchanged."""
    from .cond_encoder import COND_MODES

    if cond_mode not in COND_MODES:
        raise ValueError(
            f"cond_mode must be one of {COND_MODES}; got {cond_mode!r}"
        )
    args.cond_mode = cond_mode
    return ConditionalIMeanFlowModel(
        args,
        cond_dim=getattr(args, "cond_dim", 256),
        time_dim=getattr(args, "time_dim", 64),
        hidden_dim=getattr(args, "hidden_dim", 512),
        num_blocks=getattr(args, "num_blocks", 4),
    )
