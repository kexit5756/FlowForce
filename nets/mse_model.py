import torch
import torch.nn as nn
import torch.nn.functional as F

from .denoiser import ResidualMLPBlock
from .cond_encoder import ConditionalEMGBackbone


class MSERegressionModel(nn.Module):
    """Same encoder as ConditionalIMeanFlowModel, but directly regresses force via MLP."""

    def __init__(self, args, cond_dim=256, hidden_dim=512, num_blocks=4):
        super().__init__()
        self.num_forces = args.num_forces
        self.num_frames = args.num_frames
        self.force_dim = self.num_forces * self.num_frames
        self.backbone = ConditionalEMGBackbone(args, cond_dim=cond_dim)
        self.input_proj = nn.Linear(cond_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResidualMLPBlock(hidden_dim) for _ in range(num_blocks)])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, self.force_dim)

    def forward(self, emg):
        cond = self.backbone.encode_condition(emg)
        x = F.silu(self.input_proj(cond))
        for block in self.blocks:
            x = block(x)
        x = self.output_proj(self.output_norm(x))
        return x.view(-1, self.num_forces, self.num_frames)


def build_mse_model(args):
    return MSERegressionModel(
        args,
        cond_dim=getattr(args, "cond_dim", 256),
        hidden_dim=getattr(args, "hidden_dim", 512),
        num_blocks=getattr(args, "num_blocks", 4),
    )
