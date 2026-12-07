import torch
import torch.nn as nn
import torch.nn.functional as F

from .joint_ops import Angles2Joints


class _TCNBlock(nn.Module):
    """Single dilated causal conv block with residual connection."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7,
                 dilation: int = 1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=padding, dilation=dilation, bias=False)
        self.norm = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=False)
        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.norm(self.conv(x)))
        return y + self.shortcut(x)


class TemporalPoseBranch(nn.Module):
    """MANUS angle time-series (B, 20, T=1248) → (B, feat_dim) via TCN + GRU.

    When temporal_diff=True, concatenates first-order difference (velocity) with
    raw angles → (B, 40, T) input. TCN extracts multi-scale local patterns, GRU
    captures long-range trajectory dynamics.
    """

    def __init__(self, num_angles: int = 20, feat_dim: int = 256,
                 tcn_blocks: int = 4, tcn_kernel: int = 7,
                 gru_hidden: int = 256, gru_layers: int = 1,
                 gru_bidirectional: bool = True, temporal_diff: bool = True):
        super().__init__()
        self.temporal_diff = temporal_diff
        in_channels = num_angles * 2 if temporal_diff else num_angles

        channels = [in_channels, 64, 128, 256, 256][:tcn_blocks + 1]
        if len(channels) < tcn_blocks + 1:
            channels += [256] * (tcn_blocks + 1 - len(channels))

        dilations = [2 ** i for i in range(tcn_blocks)]
        blocks = []
        for i in range(tcn_blocks):
            blocks.append(_TCNBlock(channels[i], channels[i + 1],
                                    kernel_size=tcn_kernel, dilation=dilations[i]))
            blocks.append(nn.MaxPool1d(kernel_size=2, stride=2))
        self.tcn = nn.Sequential(*blocks)

        self.gru = nn.GRU(
            input_size=channels[-1],
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=gru_bidirectional,
        )
        gru_out_dim = gru_hidden * (2 if gru_bidirectional else 1)
        self.proj = nn.Sequential(
            nn.Linear(gru_out_dim, 512),
            nn.SiLU(),
            nn.Linear(512, feat_dim),
        )

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        # pose: (B, num_angles, T)
        if self.temporal_diff:
            diff = pose[:, :, 1:] - pose[:, :, :-1]
            diff = F.pad(diff, (0, 1), mode='replicate')
            x = torch.cat([pose, diff], dim=1)
        else:
            x = pose

        x = self.tcn(x)  # (B, C, T')
        x = x.transpose(1, 2)  # (B, T', C)
        _, h = self.gru(x)  # h: (num_layers*num_dirs, B, hidden)

        if self.gru.bidirectional:
            h = torch.cat([h[-2], h[-1]], dim=1)
        else:
            h = h[-1]

        return self.proj(h)


class Temporal3DBranch(nn.Module):
    """Multi-frame FK joints + temporal dynamics → (B, feat_dim) via TCN + GRU.

    Instead of rendering a single-frame 48^3 heatmap (expensive, loses dynamics),
    samples K frames from the angle time-series, computes FK joints for each,
    concatenates positions with their temporal differences (velocity), and encodes
    the resulting joint trajectory with a lightweight TCN + GRU.
    """

    _NUM_ANGLES = 20
    _NUM_JOINTS = 21

    def __init__(self, feat_dim: int = 256, num_angles: int = 20,
                 num_sample_frames: int = 8, tcn_blocks: int = 2,
                 tcn_kernel: int = 3, gru_hidden: int = 256,
                 gru_layers: int = 1, temporal_diff: bool = True):
        super().__init__()
        self.num_angles = num_angles
        self.num_sample_frames = num_sample_frames
        self.temporal_diff = temporal_diff
        self.angles2joints = Angles2Joints()

        # Per-frame: 21 joints * 3 coords = 63; with diff: 63*2 = 126
        joint_dim = self._NUM_JOINTS * 3
        in_channels = joint_dim * 2 if temporal_diff else joint_dim

        channels = [in_channels] + [256] * tcn_blocks
        dilations = [2 ** i for i in range(tcn_blocks)]
        blocks = []
        for i in range(tcn_blocks):
            blocks.append(_TCNBlock(channels[i], channels[i + 1],
                                    kernel_size=tcn_kernel, dilation=dilations[i]))
        self.tcn = nn.Sequential(*blocks)

        self.gru = nn.GRU(
            input_size=channels[-1],
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.proj = nn.Sequential(
            nn.Linear(gru_hidden, 512),
            nn.SiLU(),
            nn.Linear(512, feat_dim),
        )

        idx = torch.arange(num_angles)
        self.register_buffer("spread_idx", idx[::4].clone(), persistent=False)
        self.register_buffer("stretch_idx", idx[idx % 4 != 0].clone(), persistent=False)

    def _sample_frames(self, pose: torch.Tensor) -> torch.Tensor:
        """Uniformly sample K frames from the angle time-series."""
        T = pose.shape[2]
        indices = torch.linspace(0, T - 1, self.num_sample_frames, device=pose.device).long()
        return pose[:, :, indices]  # (B, 20, K)

    def _angles_to_joints_batch(self, angles: torch.Tensor) -> torch.Tensor:
        """Convert (B, 20, K) angles to (B, K, 21, 3) joints."""
        B, _, K = angles.shape
        angles_flat = angles.permute(0, 2, 1).reshape(B * K, self.num_angles)
        spread = angles_flat[:, self.spread_idx]    # (B*K, 5)
        stretch = angles_flat[:, self.stretch_idx]  # (B*K, 15)
        joints = self.angles2joints(stretch, spread)  # (B*K, 21, 3)
        return joints.view(B, K, self._NUM_JOINTS, 3)

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        # pose: (B, 20, T=1248)
        sampled = self._sample_frames(pose)  # (B, 20, K)
        joints = self._angles_to_joints_batch(sampled)  # (B, K, 21, 3)

        # Flatten joints per frame: (B, K, 63)
        B, K = joints.shape[:2]
        x = joints.reshape(B, K, -1)

        if self.temporal_diff:
            diff = x[:, 1:, :] - x[:, :-1, :]
            diff = F.pad(diff, (0, 0, 0, 1), mode='replicate')  # pad last frame
            x = torch.cat([x, diff], dim=2)  # (B, K, 126)

        # TCN expects (B, C, T)
        x = x.transpose(1, 2)  # (B, 126, K)
        x = self.tcn(x)  # (B, 256, K)
        x = x.transpose(1, 2)  # (B, K, 256)

        _, h = self.gru(x)  # h: (1, B, hidden)
        h = h[-1]  # (B, hidden)

        return self.proj(h)
