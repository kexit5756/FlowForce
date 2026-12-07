import torch
import torch.nn as nn

from .joint_ops import Angles2Joints, generate_a_heatmap, resnet34_3d


_JOINT_MIN = -2.186230343009007
_JOINT_MAX = 1.0355678939591932
_HEATMAP_HW = 48
_NUM_JOINTS = 21
_NUM_ANGLES = 20


class PoseMLPBranch(nn.Module):
    """Raw MANUS angle time-series ``(B, num_angles, time_len)`` -> ``(B, feat_dim)``.

    Structure mirrors the baseline ``_mlp_manus`` (Linear->ReLU->Dropout stack),
    with a final projection to ``feat_dim`` for fusion with the sEMG feature.
    """

    def __init__(self, num_angles: int = _NUM_ANGLES, time_len: int = 1248, feat_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(num_angles * time_len, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, feat_dim),
        )

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        # pose: (B, num_angles, time_len)
        x = pose.reshape(pose.size(0), -1)
        return self.mlp(x)


class Heatmap3DBranch(nn.Module):
    """Last-frame 20 angles -> FK -> 21x48^3 heatmap -> 3D ResNet-34 -> ``(B, feat_dim)``.

    Input is the full angle time-series ``(B, 20, T)``; we take the last frame
    (as the baseline does with ``pose[:, -1]``), split into 5 abduction + 15
    flexion angles, run forward kinematics, normalize into the 48^3 grid, render
    the Gaussian heatmap, and encode with the 3D ResNet feature extractor.
    """

    def __init__(self, feat_dim: int = 256, num_angles: int = _NUM_ANGLES):
        super().__init__()
        self.num_angles = num_angles
        self.angles2joints = Angles2Joints()
        self.resnet = resnet34_3d(n_input_channels=_NUM_JOINTS)
        self.proj = nn.Linear(512, feat_dim)
        idx = torch.arange(num_angles)
        self.register_buffer("spread_idx", idx[::4].clone(), persistent=False)
        self.register_buffer("stretch_idx", idx[idx % 4 != 0].clone(), persistent=False)

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        # pose: (B, 20, T) -> last frame (B, 20)
        pose_last = pose[:, :, -1]
        angles_spread = pose_last[:, self.spread_idx]     # (B, 5)
        angles_stretch = pose_last[:, self.stretch_idx]   # (B, 15)

        joints = self.angles2joints(angles_stretch, angles_spread)  # (B, 21, 3)
        joints = 24.0 * (joints - _JOINT_MIN) / (_JOINT_MAX - _JOINT_MIN) + 12.0
        arr_shape = (joints.shape[1], _HEATMAP_HW, _HEATMAP_HW, _HEATMAP_HW)
        heatmap = generate_a_heatmap(arr_shape, joints)   # (B, 21, 48, 48, 48)

        feat = self.resnet.forward_feature(heatmap)       # (B, 512)
        return self.proj(feat)
