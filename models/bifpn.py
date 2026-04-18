# Ultralytics YOLOv5 🚀, AGPL-3.0 license
"""BiFPN (Bidirectional Feature Pyramid Network) module for improved multi-scale feature fusion.

This module implements the BiFPN feature fusion structure as described in:
"EfficientDet: Scalable and Efficient Object Detection" by Tan et al.

Key improvements:
1. Bidirectional fusion (top-down and bottom-up pathways)
2. Weighted feature fusion with learnable weights
3. Enhanced multi-scale feature representation for small object detection
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import Conv


class BiFPN_Conv(nn.Module):
    """BiFPN convolution module with batch normalization and activation."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1):
        """Initialize BiFPN convolution module."""
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()  # Swish activation

    def forward(self, x):
        """Forward pass through BiFPN convolution module."""
        return self.act(self.bn(self.conv(x)))


class BiFPN_Resample(nn.Module):
    """BiFPN resampling module for upsampling or downsampling features."""

    def __init__(self, in_channels, out_channels, scale_factor, mode="up"):
        """Initialize BiFPN resampling module.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            scale_factor: Scaling factor for up/down sampling
            mode: 'up' for upsampling, 'down' for downsampling
        """
        super().__init__()
        self.mode = mode
        self.scale_factor = scale_factor

        # 1x1 convolution to adjust channels
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()

        if mode == "down":
            # Downsampling: use convolution with stride
            self.down_conv = nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=scale_factor,
                padding=1,
                bias=False,
            )
            self.down_bn = nn.BatchNorm2d(out_channels)
            self.down_act = nn.SiLU()

    def forward(self, x):
        """Forward pass through BiFPN resampling module."""
        x = self.act(self.bn(self.conv(x)))

        if self.mode == "up":
            # Upsampling using nearest neighbor
            x = F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")
        elif self.mode == "down":
            # Downsampling using strided convolution
            x = self.down_act(self.down_bn(self.down_conv(x)))

        return x


class BiFPN_Weighted_Fusion(nn.Module):
    """BiFPN weighted feature fusion module with learnable weights.

    This module implements the weighted sum fusion strategy from EfficientDet:
    O = sum(w_i * I_i) / (sum(w_i) + eps)
    where w_i are learnable weights
    """

    def __init__(self, num_inputs, epsilon=1e-4):
        """Initialize BiFPN weighted fusion module.

        Args:
            num_inputs: Number of input feature maps to fuse
            epsilon: Small value to avoid division by zero
        """
        super().__init__()
        self.epsilon = epsilon
        self.w = nn.Parameter(torch.ones(num_inputs, dtype=torch.float32), requires_grad=True)

    def forward(self, inputs):
        """Forward pass through BiFPN weighted fusion module.

        Args:
            inputs: List of input tensors to fuse

        Returns:
            Fused feature map
        """
        # Apply ReLU to weights to ensure non-negativity
        w = F.relu(self.w)

        # Normalize weights
        w_normalized = w / (torch.sum(w, dim=0) + self.epsilon)

        # Weighted sum
        output = 0
        for i, input_tensor in enumerate(inputs):
            output += w_normalized[i] * input_tensor

        return output


class BiFPN_Layer(nn.Module):
    """Single BiFPN layer with bidirectional feature fusion.

    This layer performs:
    1. Top-down pathway (fine-grained to coarse-grained)
    2. Bottom-up pathway (coarse-grained to fine-grained)
    3. Weighted fusion at each node

    Args:
        channels: Number of channels in each feature level
        num_levels: Number of feature levels (typically 3 for P3-P5)
    """

    def __init__(self, channels, num_levels=3):
        """Initialize BiFPN layer.

        Args:
            channels: Number of channels for all feature levels
            num_levels: Number of feature levels (P3, P4, P5)
        """
        super().__init__()
        self.channels = channels
        self.num_levels = num_levels

        # Top-down pathway (from P5 to P3)
        # We need to upsample higher level features and fuse with lower level
        self.top_down_upsample = nn.ModuleList()
        self.top_down_conv = nn.ModuleList()
        self.top_down_fusion = nn.ModuleList()

        for i in range(num_levels - 1, 0, -1):
            # Upsample from higher level (e.g., P5 to P4)
            self.top_down_upsample.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, 1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                )
            )
            # Convolution after fusion
            self.top_down_conv.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.SiLU(),
                )
            )
            # Weighted fusion (2 inputs: current level and upsampled higher level)
            self.top_down_fusion.append(BiFPN_Weighted_Fusion(num_inputs=2))

        # Bottom-up pathway (from P3 to P5)
        # We need to downsample lower level features and fuse with higher level
        self.bottom_up_downsample = nn.ModuleList()
        self.bottom_up_conv = nn.ModuleList()
        self.bottom_up_fusion = nn.ModuleList()

        for i in range(num_levels - 1):
            # Downsample from lower level (e.g., P3 to P4)
            self.bottom_up_downsample.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.SiLU(),
                )
            )
            # Convolution after fusion
            self.bottom_up_conv.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.SiLU(),
                )
            )
            # Weighted fusion (3 inputs: original, top-down result, and downsampled lower level)
            self.bottom_up_fusion.append(BiFPN_Weighted_Fusion(num_inputs=3))

    def forward(self, inputs):
        """Forward pass through BiFPN layer.

        Args:
            inputs: List of feature maps [P3, P4, P5]

        Returns:
            List of fused feature maps [P3_out, P4_out, P5_out]
        """
        P3, P4, P5 = inputs

        # Top-down pathway
        # P5 is the highest level, start from there
        td_P5 = P5

        # P5 -> P4
        td_P5_upsampled = self.top_down_upsample[0](td_P5)
        td_P4 = self.top_down_fusion[0]([P4, td_P5_upsampled])
        td_P4 = self.top_down_conv[0](td_P4)

        # P4 -> P3
        td_P4_upsampled = self.top_down_upsample[1](td_P4)
        td_P3 = self.top_down_fusion[1]([P3, td_P4_upsampled])
        td_P3 = self.top_down_conv[1](td_P3)

        # Bottom-up pathway
        # Start from P3
        bu_P3 = td_P3

        # P3 -> P4
        bu_P3_downsampled = self.bottom_up_downsample[0](bu_P3)
        bu_P4 = self.bottom_up_fusion[0]([P4, td_P4, bu_P3_downsampled])
        bu_P4 = self.bottom_up_conv[0](bu_P4)

        # P4 -> P5
        bu_P4_downsampled = self.bottom_up_downsample[1](bu_P4)
        bu_P5 = self.bottom_up_fusion[1]([P5, td_P5, bu_P4_downsampled])
        bu_P5 = self.bottom_up_conv[1](bu_P5)

        return [bu_P3, bu_P4, bu_P5]


class BiFPN(nn.Module):
    """Complete BiFPN module with multiple layers and initial projection.

    This module:
    1. Projects input features to a common channel dimension
    2. Applies multiple BiFPN layers for iterative feature fusion
    3. Outputs enhanced multi-scale features

    Args:
        in_channels: List of input channels for each feature level
        out_channels: Output channel dimension for all levels
        num_layers: Number of BiFPN layers to apply
        num_levels: Number of feature levels
    """

    def __init__(self, in_channels, out_channels=256, num_layers=2, num_levels=3):
        """Initialize BiFPN module.

        Args:
            in_channels: List of input channels [C3, C4, C5]
            out_channels: Output channel dimension
            num_layers: Number of BiFPN layers
            num_levels: Number of feature levels
        """
        super().__init__()
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_levels = num_levels

        # Initial projection layers to convert input features to common channels
        self.projections = nn.ModuleList()
        for in_ch in in_channels:
            self.projections.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.SiLU(),
                )
            )

        # BiFPN layers
        self.bifpn_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.bifpn_layers.append(BiFPN_Layer(channels=out_channels, num_levels=num_levels))

    def forward(self, inputs):
        """Forward pass through BiFPN module.

        Args:
            inputs: List of input feature maps [P3, P4, P5] from backbone

        Returns:
            List of enhanced feature maps after BiFPN fusion
        """
        # Project all inputs to common channel dimension
        projected = []
        for i, projection in enumerate(self.projections):
            projected.append(projection(inputs[i]))

        # Apply BiFPN layers
        features = projected
        for bifpn_layer in self.bifpn_layers:
            features = bifpn_layer(features)

        return features


class BiFPN_Head(nn.Module):
    """YOLOv5 detection head with BiFPN features.

    This module is designed to work with the enhanced features from BiFPN.
    It applies the detection convolution layers to each feature level.

    Args:
        in_channels: Input channel dimension (same as BiFPN output)
        num_anchors: Number of anchors per level
        num_classes: Number of object classes
    """

    def __init__(self, in_channels, num_anchors, num_classes):
        """Initialize BiFPN detection head.

        Args:
            in_channels: Input channel dimension
            num_anchors: Number of anchors per feature level
            num_classes: Number of object classes
        """
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.out_channels = num_anchors * (num_classes + 5)  # 5 = x, y, w, h, obj

        # Detection convolution
        self.conv = nn.Conv2d(in_channels, self.out_channels, kernel_size=1)

    def forward(self, x):
        """Forward pass through BiFPN detection head.

        Args:
            x: Input feature map

        Returns:
            Detection output tensor
        """
        return self.conv(x)
