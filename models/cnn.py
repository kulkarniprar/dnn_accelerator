"""
models/cnn.py
=============
Defines the FP32 baseline CNN architecture for CIFAR-10.

Architecture summary
--------------------
Input  : [B, 3, 32, 32]
Conv1  : [B, 32, 32, 32]   3×3, pad=1
Pool1  : [B, 32, 16, 16]   2×2 max-pool
Conv2  : [B, 64, 16, 16]   3×3, pad=1
Pool2  : [B, 64, 8, 8]     2×2 max-pool
Conv3  : [B, 128, 8, 8]    3×3, pad=1
Conv4  : [B, 128, 8, 8]    1×1
GAP    : [B, 128]           global average pool over 8×8
FC     : [B, 10]            raw logits

Layer names (conv1, conv2, conv3, conv4, fc) are fixed so that
later quantization and hardware-mapping stages can reference them
by name without modifying this file.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Floating-point (FP32) baseline CNN for CIFAR-10.

    All layer names are stable and intended to be used as keys in
    subsequent mixed-precision and FPGA-mapping configuration.

    Args:
        num_classes: Number of output classes (default 10 for CIFAR-10).
        in_channels:  Input image channels (default 3).
        conv1_out:    Output channels of Conv1 (default 32).
        conv2_out:    Output channels of Conv2 (default 64).
        conv3_out:    Output channels of Conv3 (default 128).
        conv4_out:    Output channels of Conv4 (default 128).
    """

    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 3,
        conv1_out: int = 32,
        conv2_out: int = 64,
        conv3_out: int = 128,
        conv4_out: int = 128,
    ) -> None:
        super().__init__()

        # ---- Feature extractor ----
        self.conv1 = nn.Conv2d(in_channels, conv1_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(conv1_out, conv2_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(conv2_out, conv3_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.relu3 = nn.ReLU(inplace=True)

        self.conv4 = nn.Conv2d(conv3_out, conv4_out, kernel_size=1, stride=1, padding=0, bias=False)
        self.relu4 = nn.ReLU(inplace=True)

        # Global average pooling over the 8×8 spatial dims
        self.gap = nn.AdaptiveAvgPool2d(1)

        # ---- Classifier ----
        self.fc = nn.Linear(conv4_out, num_classes)

        # Store config for inspection
        self.cfg = dict(
            num_classes=num_classes,
            in_channels=in_channels,
            conv1_out=conv1_out,
            conv2_out=conv2_out,
            conv3_out=conv3_out,
            conv4_out=conv4_out,
        )

        self._init_weights()

    # ------------------------------------------------------------------
    # Weight initialization
    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """Kaiming normal for conv layers; default linear init retained."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                    nn.init.uniform_(m.bias, -bound, bound)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits; softmax is not applied.

        Args:
            x: Input tensor of shape ``[B, 3, 32, 32]``.

        Returns:
            Logit tensor of shape ``[B, num_classes]``.
        """
        x = self.pool1(self.relu1(self.conv1(x)))   # [B, 32, 16, 16]
        x = self.pool2(self.relu2(self.conv2(x)))   # [B, 64,  8,  8]
        x = self.relu3(self.conv3(x))               # [B, 128, 8,  8]
        x = self.relu4(self.conv4(x))               # [B, 128, 8,  8]
        x = self.gap(x)                             # [B, 128, 1,  1]
        x = torch.flatten(x, 1)                     # [B, 128]
        x = self.fc(x)                              # [B, 10]
        return x

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def count_parameters(self, trainable_only: bool = False) -> int:
        """Return total or trainable parameter count."""
        params = (p for p in self.parameters() if p.requires_grad or not trainable_only)
        return sum(p.numel() for p in params)

    def layer_shapes(self, device: Optional[torch.device] = None) -> Dict[str, tuple]:
        """Run a dummy forward pass and return intermediate tensor shapes.

        Useful for unit tests and architecture documentation.
        """
        if device is None:
            device = next(self.parameters()).device
        self.eval()
        shapes: Dict[str, tuple] = {}
        x = torch.zeros(1, self.cfg["in_channels"], 32, 32, device=device)
        with torch.no_grad():
            x = self.pool1(self.relu1(self.conv1(x)))
            shapes["pool1_out"] = tuple(x.shape)
            x = self.pool2(self.relu2(self.conv2(x)))
            shapes["pool2_out"] = tuple(x.shape)
            x = self.relu3(self.conv3(x))
            shapes["conv3_out"] = tuple(x.shape)
            x = self.relu4(self.conv4(x))
            shapes["conv4_out"] = tuple(x.shape)
            x = torch.flatten(self.gap(x), 1)
            shapes["gap_out"] = tuple(x.shape)
            x = self.fc(x)
            shapes["fc_out"] = tuple(x.shape)
        return shapes


def build_model(cfg: dict) -> SimpleCNN:
    """Construct a SimpleCNN from a configuration dictionary.

    The ``cfg`` dict is expected to have the keys found under
    ``model`` in ``configs/baseline.yaml``.
    """
    model_cfg = cfg.get("model", cfg)
    return SimpleCNN(
        num_classes=model_cfg.get("num_classes", 10),
        in_channels=model_cfg.get("in_channels", 3),
        conv1_out=model_cfg.get("conv1_out", 32),
        conv2_out=model_cfg.get("conv2_out", 64),
        conv3_out=model_cfg.get("conv3_out", 128),
        conv4_out=model_cfg.get("conv4_out", 128),
    )
