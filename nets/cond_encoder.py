import torch
import torch.nn as nn

from .emg_encoder import build_emg_encoder
from .pose_encoder import PoseMLPBranch, Heatmap3DBranch
from .temporal_pose_encoder import TemporalPoseBranch, Temporal3DBranch


COND_MODES = ("emg_only", "emg_angles", "emg_3d")


class ConditionalEMGBackbone(nn.Module):
    """Stacked (sEMG + pose) window -> cond vector ``(B, cond_dim)``.

    ``cond_mode`` selects what conditions the denoiser:

    - ``emg_only``: sEMG only.
    - ``emg_angles``: sEMG feature fused with a pose angle encoder (temporal or MLP).
    - ``emg_3d``: sEMG feature fused with a 3D pose encoder (temporal or heatmap).

    When ``temporal_pose: true`` in config, uses TCN+GRU temporal encoders instead
    of the legacy PoseMLPBranch / Heatmap3DBranch.
    """

    def __init__(self, args, cond_dim=256):
        super().__init__()
        self.cond_mode = getattr(args, "cond_mode", "emg_only")
        if self.cond_mode not in COND_MODES:
            raise ValueError(
                f"cond_mode must be one of {COND_MODES}; got {self.cond_mode!r}"
            )
        self.num_channels = args.num_channels
        self.num_angles = int(getattr(args, "num_angles", 20))
        self.num_forces = args.num_forces
        self.num_frames = args.num_frames
        self.emg_encoder = build_emg_encoder(args, out_dim=cond_dim)

        use_temporal = bool(getattr(args, "temporal_pose", False))

        self.pose_branch = None
        self._pose_feat_dim = 0
        if self.cond_mode != "emg_only":
            feat_dim = int(getattr(args, "pose_feat_dim", 256))
            self._pose_feat_dim = feat_dim
            if self.cond_mode == "emg_angles":
                if use_temporal:
                    self.pose_branch = TemporalPoseBranch(
                        num_angles=self.num_angles,
                        feat_dim=feat_dim,
                        tcn_blocks=int(getattr(args, "temporal_tcn_blocks", 4)),
                        tcn_kernel=int(getattr(args, "temporal_tcn_kernel", 7)),
                        gru_hidden=int(getattr(args, "temporal_gru_hidden", 256)),
                        gru_layers=int(getattr(args, "temporal_gru_layers", 1)),
                        gru_bidirectional=bool(getattr(args, "temporal_gru_bidirectional", True)),
                        temporal_diff=bool(getattr(args, "temporal_diff", True)),
                    )
                else:
                    self.pose_branch = PoseMLPBranch(
                        num_angles=self.num_angles,
                        time_len=int(getattr(args, "num_time", 1248)),
                        feat_dim=feat_dim,
                    )
            else:  # emg_3d
                if use_temporal:
                    self.pose_branch = Temporal3DBranch(
                        feat_dim=feat_dim,
                        num_angles=self.num_angles,
                        num_sample_frames=int(getattr(args, "pose3d_num_frames", 8)),
                        tcn_blocks=int(getattr(args, "temporal_tcn_blocks_3d", 2)),
                        tcn_kernel=int(getattr(args, "temporal_tcn_kernel_3d", 3)),
                        gru_hidden=int(getattr(args, "temporal_gru_hidden", 256)),
                        gru_layers=int(getattr(args, "temporal_gru_layers", 1)),
                        temporal_diff=bool(getattr(args, "temporal_diff", True)),
                    )
                else:
                    self.pose_branch = Heatmap3DBranch(
                        feat_dim=feat_dim, num_angles=self.num_angles,
                    )

        self.out_dim = cond_dim + self._pose_feat_dim

    def encode_condition(self, emg):
        emg_feat = self.emg_encoder(emg[:, :self.num_channels, :])
        if self.cond_mode == "emg_only":
            return emg_feat
        pose = emg[:, self.num_channels:self.num_channels + self.num_angles, :]
        pose_feat = self.pose_branch(pose)
        return torch.cat([emg_feat, pose_feat], dim=1)
