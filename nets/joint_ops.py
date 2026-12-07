from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SNAP_PARENT = [
    0, 0, 1, 2, 3,
    0, 5, 6, 7,
    0, 9, 10, 11,
    0, 13, 14, 15,
    0, 17, 18, 19,
]


class Angles2Joints(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.angles = np.array([
            [15, -30.939622148340337, 10],   # 1, Fixed
            [(56 - 60), (-4.5 - 20), 120],    # 2
            [5.8, 0, 0],                      # 3
            [-2.5, 0, 0],                     # 4
            [0, -15.570285130876561, 0],      # 5, Fixed
            [10.8, -7.1, 0],                  # index
            [110.0, 0, 0],                    # 11
            [70.0, 0, 0],                     # 12
            [0, 0, 0],                        # 9, Fixed
            [39.6, -5.5, 0],                  # middle
            [98.1, 0, 0],                     # 11
            [62.4, 0, 0],                     # 12
            [2.663503121773919, 12.44078179828681, 0],  # 13, Fixed
            [57.6, -2.3, 0],                  # ring
            [94.2, 0, 0],                     # 11
            [59.9, 0, 0],                     # 12
            [6.242075032617077, 24.939622148340337, 0],  # 17, Fixed
            [53.9, -3.6, 0],                  # pinky
            [100.6, 0, 0],                    # 11
            [64.0, 0, 0],                     # 12
        ])

        joint = np.array([[-0.6114823, 0.70412624, -0.36096475],   # 0
                          [-0.38049987, 0.303464, -0.58379203],    # 1
                          [-0.22365516, -0.05147859, -0.7509124],  # 2
                          [-0.04204354, -0.33151808, -0.92656446], # 3
                          [0.09191624, -0.6089648, -1.0512774],    # 4
                          [0.13345791, -0.02334917, -0.24654008],  # 5
                          [0.34996158, -0.41111353, -0.16837479],  # 6
                          [0.4534959, -0.69078416, -0.12496376],   # 7
                          [0.49604133, -0.96323794, -0.10438757],  # 8
                          [0., 0., 0.],                            # 9
                          [0.3559839, -0.37889394, 0.13638118],    # 10
                          [0.48572803, -0.69607633, 0.13675757],   # 11
                          [0.5390761, -0.9938516, 0.09033547],     # 12
                          [-0.14901564, 0.00647402, 0.16235268],   # 13
                          [0.19227624, -0.34850615, 0.29296255],   # 14
                          [0.37767693, -0.57762665, 0.36711285],   # 15
                          [0.27133223, -0.7816264, 0.20363101],    # 16
                          [-0.3334502, 0.0463345, 0.27828288],     # 17
                          [-0.2731263, -0.21098317, 0.49082187],
                          [-0.22576298, -0.40466458, 0.6499127],
                          [-0.16024478, -0.58365273, 0.8177859]])

        bone_lengths = np.array([np.linalg.norm(joint[i] - joint[SNAP_PARENT[i]]) for i in range(1, len(joint))])
        bone_lengths[0] = 0.467932775
        bone_lengths[1] = 0.467932775
        self.register_buffer('bone_lengths', torch.tensor(bone_lengths, dtype=torch.float32))
        self.angles = torch.tensor(self.angles, dtype=torch.float32)

    def __call__(self, flexion_angles, abduction_angles):
        B = flexion_angles.shape[0]

        # `self.angles` is a plain (CPU) attribute tensor that `.cuda()` on the
        # module does NOT move; the in-place fills below assign cuda inputs into
        # it, so align it to the input device first (numerics unchanged).
        angles = self.angles.to(flexion_angles.device).unsqueeze(0).repeat(B, 1, 1)
        angles[:, 1, 0] = flexion_angles[:, 0] - 60
        angles[:, 1, 1] = abduction_angles[:, 0] - 20
        angles[:, 2, 0] = flexion_angles[:, 1]
        angles[:, 3, 0] = flexion_angles[:, 2]

        for i in range(1, 5):
            angles[:, 4 * i + 1, 0] = flexion_angles[:, 3 * i]
            angles[:, 4 * i + 1, 1] = abduction_angles[:, i]
            angles[:, 4 * i + 2, 0] = flexion_angles[:, 3 * i + 1]
            angles[:, 4 * i + 3, 0] = flexion_angles[:, 3 * i + 2]
        angles = torch.deg2rad(angles)
        joint = self.calculate_coords(angles, self.bone_lengths)

        return joint

    @staticmethod
    def rotation_matrix(yaw, pitch, roll):
        device = yaw.device
        Rz_yaw = torch.stack([
            torch.cos(yaw), -torch.sin(yaw), torch.zeros_like(yaw),
            torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw),
            torch.zeros_like(yaw), torch.zeros_like(yaw), torch.ones_like(yaw)
        ], dim=-1).to(device).reshape(-1, 3, 3)

        Ry_pitch = torch.stack([
            torch.cos(pitch), torch.zeros_like(pitch), torch.sin(pitch),
            torch.zeros_like(pitch), torch.ones_like(pitch), torch.zeros_like(pitch),
            -torch.sin(pitch), torch.zeros_like(pitch), torch.cos(pitch)
        ], dim=-1).to(device).reshape(-1, 3, 3)

        Rx_roll = torch.stack([
            torch.ones_like(roll), torch.zeros_like(roll), torch.zeros_like(roll),
            torch.zeros_like(roll), torch.cos(roll), -torch.sin(roll),
            torch.zeros_like(roll), torch.sin(roll), torch.cos(roll)
        ], dim=-1).to(device).reshape(-1, 3, 3)

        return Rz_yaw @ Ry_pitch @ Rx_roll

    @staticmethod
    def calculate_point(yaw, pitch, roll, distance, current_position, current_orientation):
        R = Angles2Joints.rotation_matrix(yaw, pitch, roll)
        new_orientation = torch.matmul(current_orientation, R)

        direction = -new_orientation[:, :, 0]
        new_position = current_position + direction * distance.unsqueeze(-1)

        return new_position, new_orientation

    def calculate_coords(self, angles, bone_lengths):
        B, num_joints, _ = angles.shape
        device = angles.device

        joint_coords = torch.zeros((B, num_joints + 1, 3), dtype=torch.float32, device=device)
        current_position = torch.zeros((B, 5, 3), dtype=torch.float32, device=device)
        current_orientation = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).repeat(B, 5, 1, 1)

        angles = angles.view(B, 5, 4, 3)  # (Batch, Fingers, Joints, Angles)

        for joint_idx in range(4):
            flexion_angle = angles[:, :, joint_idx, 0]
            abduction_angle = angles[:, :, joint_idx, 1]
            twist_angle = angles[:, :, joint_idx, 2]
            distance = bone_lengths.view(5, 4)[:, joint_idx]

            R = self.rotation_matrix(abduction_angle, flexion_angle, twist_angle)
            R = R.view(current_orientation.size())

            current_orientation = torch.matmul(current_orientation, R)

            direction = -current_orientation[:, :, :, 0]
            new_position = current_position + direction * distance.unsqueeze(-1).unsqueeze(0)

            joint_coords[:, 1 + joint_idx::4, :] = new_position.view(B, -1, 3)
            current_position = new_position

        return joint_coords


def generate_a_heatmap(arr_shape, centers):
    """Generate pseudo heatmap for multiple keypoints in 3D with batch processing.

    Args:
        arr_shape (tuple): output shape ``(M, img_h, img_w, img_d)``.
        centers (torch.Tensor): keypoint coordinates, shape ``(B, M, 3)``.

    Returns:
        torch.Tensor: heatmaps of shape ``(B, M, img_h, img_w, img_d)``.
    """
    sigma = 1

    B = centers.size(0)
    device = centers.device
    M, img_h, img_w, img_d = arr_shape
    arr = torch.zeros((B, *arr_shape), dtype=torch.float32, device=device)
    max_values = torch.ones((B, M, 1, 1, 1), device=device)

    y = torch.arange(0, img_h, dtype=torch.float32, device=device)
    x = torch.arange(0, img_w, dtype=torch.float32, device=device)
    z = torch.arange(0, img_d, dtype=torch.float32, device=device)
    yy, xx, zz = torch.meshgrid(y, x, z, indexing='ij')

    centers = centers.view(B, M, 1, 1, 1, 3)
    mu_x, mu_y, mu_z = centers[..., 0], centers[..., 1], centers[..., 2]

    patch = torch.exp(-((xx - mu_x) ** 2 + (yy - mu_y) ** 2 + (zz - mu_z) ** 2) / (2 * sigma ** 2))
    patch *= max_values
    arr = torch.maximum(arr, patch)

    return arr


# ---------------- 3D ResNet (ported verbatim from baseline models.py) ----------------

def get_inplanes():
    return [64, 128, 256, 512]


def conv3x3x3(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1x1(in_planes, out_planes, stride=1):
    return nn.Conv3d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out


class ResNet(nn.Module):

    def __init__(self,
                 block,
                 layers,
                 block_inplanes,
                 n_input_channels=3,
                 conv1_t_size=7,
                 conv1_t_stride=1,
                 no_max_pool=False,
                 shortcut_type='B',
                 widen_factor=1.0,
                 n_classes=400):
        super().__init__()

        block_inplanes = [int(x * widen_factor) for x in block_inplanes]

        self.in_planes = block_inplanes[0]
        self.no_max_pool = no_max_pool

        self.conv1 = nn.Conv3d(n_input_channels,
                               self.in_planes,
                               kernel_size=(conv1_t_size, 7, 7),
                               stride=(conv1_t_stride, 2, 2),
                               padding=(conv1_t_size // 2, 3, 3),
                               bias=False)
        self.bn1 = nn.BatchNorm3d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, block_inplanes[0], layers[0], shortcut_type)
        self.layer2 = self._make_layer(block, block_inplanes[1], layers[1], shortcut_type, stride=2)
        self.layer3 = self._make_layer(block, block_inplanes[2], layers[2], shortcut_type, stride=2)
        self.layer4 = self._make_layer(block, block_inplanes[3], layers[3], shortcut_type, stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(block_inplanes[3] * block.expansion, n_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _downsample_basic_block(self, x, planes, stride):
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        zero_pads = torch.zeros(out.size(0), planes - out.size(1), out.size(2),
                                out.size(3), out.size(4))
        if isinstance(out.data, torch.cuda.FloatTensor):
            zero_pads = zero_pads.cuda()
        out = torch.cat([out.data, zero_pads], dim=1)
        return out

    def _make_layer(self, block, planes, blocks, shortcut_type, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            if shortcut_type == 'A':
                downsample = partial(self._downsample_basic_block,
                                     planes=planes * block.expansion,
                                     stride=stride)
            else:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion))

        layers = []
        layers.append(block(in_planes=self.in_planes, planes=planes, stride=stride, downsample=downsample))
        self.in_planes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def forward_feature(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        if not self.no_max_pool:
            x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return x


def resnet34_3d(n_input_channels=21):
    """3D ResNet-34, matching the baseline's ``NewModel`` pose tower."""
    return ResNet(BasicBlock, [3, 4, 6, 3], get_inplanes(), n_input_channels=n_input_channels)
