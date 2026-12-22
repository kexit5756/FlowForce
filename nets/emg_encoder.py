import torch
import torch.nn as nn
import torch.nn.functional as F


class _HSwish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.relu6(x + 3.0) / 6.0


class CoordAttention2d(nn.Module):

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mip = max(8, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = _HSwish()
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(x_h)).expand(-1, -1, h, w)
        a_w = torch.sigmoid(self.conv_w(x_w)).expand(-1, -1, h, w)
        return identity * a_h * a_w


class EMGEncoderBlock(nn.Module):
    """EMGNet's encoder block + Coordinate Attention + 1x1 residual shortcut."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        downsample: tuple[int, int],
        reduction: int = 8,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=(3, 3), stride=1,
            padding="same", bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)
        self.attn = CoordAttention2d(out_channels, reduction=reduction)
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        )
        self.pool = nn.MaxPool2d(kernel_size=downsample, stride=downsample)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.relu(self.norm(self.conv(x)))
        y = self.attn(y)
        y = y + self.shortcut(x)
        return self.pool(y)


class EMGNetPlus(nn.Module):
    """EMGNet encoder-decoder with Coordinate Attention and log-magnitude STFT frontend."""

    def __init__(self, args):
        super().__init__()
        self.num_channels = args.num_channels
        self.num_frames = args.num_frames
        self.num_frequencies = args.num_frequencies
        self.window_length = args.window_length
        self.hop_length = args.hop_length
        reduction = int(getattr(args, "emg_se_reduction", 8))
        self.register_buffer(
            "hann_window", torch.hann_window(self.window_length), persistent=False
        )
        self.encoder = nn.Sequential(
            EMGEncoderBlock(self.num_channels, 32, (2, 4), reduction=reduction),
            EMGEncoderBlock(32, 128, (2, 4), reduction=reduction),
            EMGEncoderBlock(128, 256, (2, 4), reduction=reduction),
        )
        self.decoder = nn.Sequential(
            self._decoder_block(256, 256, (self.num_frames // 4, 1)),
            self._decoder_block(256, 128, (self.num_frames // 2, 1)),
            self._decoder_block(128, 32, (self.num_frames, 1)),
        )

    @staticmethod
    def _decoder_block(in_channel, out_channel, upsample):
        return nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=(3, 3), stride=1,
                      padding="same", bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=False),
            nn.Upsample(size=upsample, mode="bilinear", align_corners=False),
        )

    def forward_feature(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        x = x.reshape(batch_size * self.num_channels, x.size(2))
        x = torch.stft(
            x,
            n_fft=self.window_length,
            hop_length=self.hop_length,
            win_length=self.window_length,
            window=self.hann_window,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        ).abs()
        x = x.view(batch_size, self.num_channels, x.size(1), x.size(2))
        # 附录 A 的单边 STFT 先产生 129 个频点，emg.yaml 指定保留前 64 个。
        x = x.transpose(2, 3)[..., : self.num_frequencies]
        x = torch.log(x + 1e-6)

        x = self.encoder(x)
        x = self.decoder(x)
        return x.view(x.size(0), -1)


class _EMGNetPlusWithProj(nn.Module):
    def __init__(self, backbone: EMGNetPlus, out_dim: int):
        super().__init__()
        self.backbone = backbone
        feat_dim = 32 * backbone.num_frames
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )

    def forward(self, emg: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone.forward_feature(emg))


class TimeDomainConv1DBranch(nn.Module):
    """Raw sEMG (B, C, T=1248) -> (B, feat_dim=256) via a 4-block dilated 1D conv stack.

    Each block: Conv1d(kernel=7, dilation=d) + BatchNorm1d + ReLU + MaxPool1d(2).
    Dilations 1/2/4/8 give a receptive field of ~1+6*(1+2+4+8) = 91 samples
    before pooling, i.e. ~1.5 s at 250 Hz after four /2 poolings (78 -> 39 -> 19 -> 9).
    Ends in adaptive_avg_pool1d to 1 element per channel, then a linear to `feat_dim`.
    """

    def __init__(self, in_channels: int, feat_dim: int = 256):
        super().__init__()
        chans = [in_channels, 32, 64, 128, 256]
        dilations = [1, 2, 4, 8]
        blocks = []
        for i, d in enumerate(dilations):
            pad = (7 - 1) * d // 2
            blocks.append(nn.Conv1d(chans[i], chans[i + 1], kernel_size=7,
                                    padding=pad, dilation=d, bias=False))
            blocks.append(nn.BatchNorm1d(chans[i + 1]))
            blocks.append(nn.ReLU(inplace=False))
            blocks.append(nn.MaxPool1d(kernel_size=2, stride=2))
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(256, feat_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.blocks(x)
        y = self.pool(y).squeeze(-1)
        return self.proj(y)


class DualStreamEMGEncoder(nn.Module):
    def __init__(self, args, out_dim: int, time_feat_dim: int = 256):
        super().__init__()
        self.spec_backbone = EMGNetPlus(args)
        self.time_branch = TimeDomainConv1DBranch(args.num_channels, feat_dim=time_feat_dim)
        spec_feat_dim = 32 * args.num_frames
        fused_dim = spec_feat_dim + time_feat_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )

    def forward(self, emg: torch.Tensor) -> torch.Tensor:
        spec_feat = self.spec_backbone.forward_feature(emg)
        time_feat = self.time_branch(emg)
        return self.fusion(torch.cat([spec_feat, time_feat], dim=1))


def build_emg_encoder(args, out_dim: int) -> nn.Module:
    kind = getattr(args, "encoder_kind", "coord")
    if kind == "coord":
        backbone = EMGNetPlus(args)
        return _EMGNetPlusWithProj(backbone, out_dim=out_dim)
    if kind == "dualstream":
        time_feat_dim = int(getattr(args, "time_feat_dim", 256))
        return DualStreamEMGEncoder(args, out_dim=out_dim, time_feat_dim=time_feat_dim)
    raise ValueError(f"unknown encoder_kind: {kind!r}")
