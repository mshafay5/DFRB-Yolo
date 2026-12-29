"""Dual Field Refinement Block (paper Section 2.1.1, Eqs. 1-3)."""

import torch
from torch import nn
from ultralytics.nn.modules import Conv, RepConv


class DFRB(nn.Module):
    """Refine a neck feature map with a local-detail branch and a wide-context branch.

    The first ``round(local_ratio * channels)`` channels go to the local branch and the rest to
    the wide-context branch. The block starts as an exact identity mapping.

    Ultralytics ``Conv`` is convolution + BN + optional SiLU, and ``RepConv`` with ``bn=True`` is the
    RepVGG unit (3x3 + 1x1 + identity, each with BN, then SiLU). Using them means ``model.fuse()``
    merges the local branch into one depthwise 3x3 convolution with no extra code.

    Args:
        channels: Input and output channels (256 at P3 and 512 at P4 in YOLO11m).
        local_ratio: Fraction of channels in the local branch. 1.0 is local only, 0.0 is wide only.
        kernel_size: Depthwise kernel of the wide-context branch.
        gamma_init: Initial value of the channel-wise residual scale.
    """

    def __init__(self, channels: int, local_ratio: float = 0.75, kernel_size: int = 9, gamma_init: float = 1e-3):
        super().__init__()
        if not 0.0 <= local_ratio <= 1.0:
            raise ValueError(f"local_ratio must be between 0 and 1, got {local_ratio}")
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        c_local = round(local_ratio * channels)
        c_wide = channels - c_local
        self.split = (c_local, c_wide)

        # Eq. 1: BN(Conv1x1(SiLU(L3 + L1 + L_identity)))
        self.local = (
            nn.Sequential(RepConv(c_local, c_local, 3, g=c_local, bn=True), Conv(c_local, c_local, 1, act=False))
            if c_local
            else None
        )
        # Eq. 2: BN(Conv1x1(SiLU(BN(DWConv_kxk))))
        self.wide = (
            nn.Sequential(Conv(c_wide, c_wide, kernel_size, g=c_wide), Conv(c_wide, c_wide, 1, act=False))
            if c_wide
            else None
        )
        # Eq. 3: X + gamma * BN(Conv1x1(Concat(Y_L, Y_G)))
        self.project = Conv(channels, channels, 1, act=False)
        nn.init.zeros_(self.project.conv.weight)
        nn.init.zeros_(self.project.bn.bias)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), gamma_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = zip((self.local, self.wide), x.split(self.split, dim=1))
        refined = torch.cat([branch(part) for branch, part in parts if branch is not None], dim=1)
        return x + self.gamma * self.project(refined)
