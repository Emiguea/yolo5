# Ultralytics YOLOv5 🚀, AGPL-3.0 license
"""BiFPN (Bidirectional Feature Pyramid Network) module for improved multi-scale feature fusion.

This module implements the BiFPN feature fusion structure as described in:
"EfficientDet: Scalable and Efficient Object Detection" by Tan et al.

Key improvements:
1. Bidirectional fusion (top-down and bottom-up pathways)
2. Weighted feature fusion with learnable weights
3. Enhanced multi-scale feature representation for small object detection

Additional implementations:
- RepBiFPN: BiFPN with reparameterization for improved performance
- AFPN: Adaptive Feature Pyramid Network with dynamic feature fusion
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common import Conv, DWConv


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


class RepBiFPN_Conv(nn.Module):
    """Reparameterized BiFPN convolution module in RepVGG style.
    
    This module implements the reparameterization technique for BiFPN convolutions,
    following the RepVGG block design:
    - Training: multiple branches (3x3 + 1x1)
    - Inference: single branch (fused convolution)
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, groups=1):
        """Initialize RepBiFPN convolution module.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Convolution kernel size
            stride: Convolution stride
            padding: Convolution padding
            groups: Number of groups for grouped convolution
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.act = nn.SiLU()
        
        # Training mode: multiple branches
        self.training_mode = True
        
        # Main 3x3 convolution branch
        self.conv3x3 = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False
        )
        self.bn3x3 = nn.BatchNorm2d(out_channels)
        
        # 1x1 convolution branch
        self.conv1x1 = nn.Conv2d(
            in_channels, out_channels, 1, stride, 0, groups=groups, bias=False
        )
        self.bn1x1 = nn.BatchNorm2d(out_channels)
        
        # Deploy mode: single fused convolution
        self.conv = None

    def forward(self, x):
        """Forward pass through RepBiFPN convolution module.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor after convolution and activation
        """
        if self.training_mode:
            # Training mode: use both branches
            y = self.act(self.bn3x3(self.conv3x3(x)))
            y += self.act(self.bn1x1(self.conv1x1(x)))
            return y
        else:
            # Inference mode: use fused convolution
            return self.act(self.conv(x))

    def switch_to_deploy(self):
        """Switch to deployment mode by fusing branches into a single convolution.
        
        Returns:
            self: Deploy mode RepBiFPN convolution module
        """
        if not self.training_mode:
            return self
        
        # Fuse 3x3 branch
        conv3x3_weight, conv3x3_bias = self._fuse_conv_bn(self.conv3x3, self.bn3x3)
        
        # Fuse 1x1 branch
        conv1x1_weight, conv1x1_bias = self._fuse_conv_bn(self.conv1x1, self.bn1x1)
        
        # Create fused convolution
        fused_conv = nn.Conv2d(
            self.in_channels, self.out_channels, self.kernel_size, 
            self.stride, self.padding, groups=self.groups, bias=True
        )
        
        # Merge weights
        fused_weight = conv3x3_weight.clone()
        # Add 1x1 weights to the center of the 3x3 kernel
        if self.kernel_size > 1:
            center = self.kernel_size // 2
            fused_weight[:, :, center, center] += conv1x1_weight.squeeze()
        else:
            fused_weight += conv1x1_weight
        
        # Merge biases
        fused_bias = conv3x3_bias + conv1x1_bias
        
        fused_conv.weight.data = fused_weight
        fused_conv.bias.data = fused_bias
        
        # Switch to deploy mode
        self.conv = fused_conv
        self.training_mode = False
        
        # Remove training-specific layers
        delattr(self, 'conv3x3')
        delattr(self, 'bn3x3')
        delattr(self, 'conv1x1')
        delattr(self, 'bn1x1')
        
        return self

    def fuse(self):
        """Fuse batch normalization into convolution weights and return a new module.
        
        Returns:
            New fused RepBiFPN convolution module
        """
        # Create a new instance
        fused_module = RepBiFPN_Conv(
            self.in_channels, self.out_channels, self.kernel_size, 
            self.stride, self.padding, self.groups
        )
        
        # Fuse branches
        fused_module.conv3x3 = self.conv3x3
        fused_module.bn3x3 = self.bn3x3
        fused_module.conv1x1 = self.conv1x1
        fused_module.bn1x1 = self.bn1x1
        fused_module.switch_to_deploy()
        
        return fused_module

    def _fuse_conv_bn(self, conv, bn):
        """Fuse convolution and batch normalization layers.
        
        Args:
            conv: Convolution layer
            bn: Batch normalization layer
            
        Returns:
            Fused weight and bias
        """
        weight = conv.weight
        running_mean = bn.running_mean
        running_var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        eps = bn.eps
        
        std = torch.sqrt(running_var + eps)
        weight = weight * (gamma / std).reshape(-1, 1, 1, 1)
        bias = beta - running_mean * gamma / std
        
        return weight, bias


class RepBiFPN_Layer(nn.Module):
    """Reparameterized BiFPN layer with bidirectional feature fusion.
    
    This layer implements BiFPN with reparameterized convolutions for improved performance.
    """

    def __init__(self, channels, num_levels=3):
        """Initialize RepBiFPN layer.
        
        Args:
            channels: Number of channels for all feature levels
            num_levels: Number of feature levels (P2-P5)
        """
        super().__init__()
        self.channels = channels
        self.num_levels = num_levels

        # Top-down pathway (from P5 to P2)
        self.top_down_upsample = nn.ModuleList()
        self.top_down_conv = nn.ModuleList()
        self.top_down_fusion = nn.ModuleList()

        for i in range(num_levels - 1, 0, -1):
            # Upsample from higher level
            self.top_down_upsample.append(
                nn.Sequential(
                    RepBiFPN_Conv(channels, channels, 1),
                    nn.Upsample(scale_factor=2, mode="nearest"),
                )
            )
            # Convolution after fusion
            self.top_down_conv.append(
                RepBiFPN_Conv(channels, channels, 3, padding=1)
            )
            # Weighted fusion
            self.top_down_fusion.append(BiFPN_Weighted_Fusion(num_inputs=2))

        # Bottom-up pathway (from P2 to P5)
        self.bottom_up_downsample = nn.ModuleList()
        self.bottom_up_conv = nn.ModuleList()
        self.bottom_up_fusion = nn.ModuleList()

        for i in range(num_levels - 1):
            # Downsample from lower level
            self.bottom_up_downsample.append(
                RepBiFPN_Conv(channels, channels, 3, stride=2, padding=1)
            )
            # Convolution after fusion
            self.bottom_up_conv.append(
                RepBiFPN_Conv(channels, channels, 3, padding=1)
            )
            # Weighted fusion
            if i == 0:
                # For P2 -> P3, only 2 inputs: original P3 and downsampled P2
                self.bottom_up_fusion.append(BiFPN_Weighted_Fusion(num_inputs=2))
            else:
                # For other levels, 3 inputs: original, top-down result, and downsampled lower level
                self.bottom_up_fusion.append(BiFPN_Weighted_Fusion(num_inputs=3))

    def forward(self, inputs):
        """Forward pass through RepBiFPN layer.
        
        Args:
            inputs: List of feature maps [P2, P3, P4, P5]
            
        Returns:
            List of fused feature maps [P2_out, P3_out, P4_out, P5_out]
        """
        if self.num_levels == 4:
            P2, P3, P4, P5 = inputs
        else:
            P3, P4, P5 = inputs
            P2 = None

        # Top-down pathway
        td_P5 = P5
        
        # P5 -> P4
        td_P5_upsampled = self.top_down_upsample[0](td_P5)
        td_P4 = self.top_down_fusion[0]([P4, td_P5_upsampled])
        td_P4 = self.top_down_conv[0](td_P4)

        # P4 -> P3
        td_P4_upsampled = self.top_down_upsample[1](td_P4)
        td_P3 = self.top_down_fusion[1]([P3, td_P4_upsampled])
        td_P3 = self.top_down_conv[1](td_P3)

        # P3 -> P2 (if P2 exists)
        if self.num_levels == 4:
            td_P3_upsampled = self.top_down_upsample[2](td_P3)
            td_P2 = self.top_down_fusion[2]([P2, td_P3_upsampled])
            td_P2 = self.top_down_conv[2](td_P2)

        # Bottom-up pathway
        if self.num_levels == 4:
            bu_P2 = td_P2
            # P2 -> P3
            bu_P2_downsampled = self.bottom_up_downsample[0](bu_P2)
            bu_P3 = self.bottom_up_fusion[0]([P3, td_P3, bu_P2_downsampled])
            bu_P3 = self.bottom_up_conv[0](bu_P3)
        else:
            bu_P3 = td_P3

        # P3 -> P4
        bu_P3_downsampled = self.bottom_up_downsample[-2](bu_P3)
        bu_P4 = self.bottom_up_fusion[-2]([P4, td_P4, bu_P3_downsampled])
        bu_P4 = self.bottom_up_conv[-2](bu_P4)

        # P4 -> P5
        bu_P4_downsampled = self.bottom_up_downsample[-1](bu_P4)
        bu_P5 = self.bottom_up_fusion[-1]([P5, td_P5, bu_P4_downsampled])
        bu_P5 = self.bottom_up_conv[-1](bu_P5)

        if self.num_levels == 4:
            return [bu_P2, bu_P3, bu_P4, bu_P5]
        else:
            return [bu_P3, bu_P4, bu_P5]

    def switch_to_deploy(self):
        """Switch to deployment mode by fusing all RepBiFPN_Conv modules.
        
        Returns:
            self: Deploy mode RepBiFPN layer
        """
        for module in self.modules():
            if isinstance(module, RepBiFPN_Conv):
                module.switch_to_deploy()
        return self

    def fuse(self):
        """Fuse batch normalization layers for faster inference.
        
        Returns:
            Fused RepBiFPN layer
        """
        return self.switch_to_deploy()


class RepBiFPN(nn.Module):
    """Complete RepBiFPN module with multiple layers and initial projection.
    
    This module implements BiFPN with reparameterization for improved performance.
    """

    def __init__(self, in_channels, out_channels=256, num_layers=2, num_levels=3):
        """Initialize RepBiFPN module.
        
        Args:
            in_channels: List of input channels [C2, C3, C4, C5] or [C3, C4, C5]
            out_channels: Output channel dimension for all levels
            num_layers: Number of RepBiFPN layers
            num_levels: Number of feature levels
        """
        super().__init__()
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_levels = num_levels

        # Initial projection layers
        self.projections = nn.ModuleList()
        for in_ch in in_channels:
            self.projections.append(
                nn.Sequential(
                    RepBiFPN_Conv(in_ch, out_channels, 1),
                )
            )

        # RepBiFPN layers
        self.bifpn_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.bifpn_layers.append(RepBiFPN_Layer(channels=out_channels, num_levels=num_levels))

    def forward(self, inputs):
        """Forward pass through RepBiFPN module.
        
        Args:
            inputs: List of input feature maps from backbone
            
        Returns:
            List of enhanced feature maps after RepBiFPN fusion
        """
        # Project all inputs to common channel dimension
        projected = []
        for i, projection in enumerate(self.projections):
            projected.append(projection(inputs[i]))

        # Apply RepBiFPN layers
        features = projected
        for bifpn_layer in self.bifpn_layers:
            features = bifpn_layer(features)

        return features

    def switch_to_deploy(self):
        """Switch to deployment mode by fusing all RepBiFPN layers.
        
        Returns:
            self: Deploy mode RepBiFPN module
        """
        for layer in self.bifpn_layers:
            layer.switch_to_deploy()
        # Also fuse projection layers if they contain RepBiFPN_Conv
        for module in self.projections:
            for submodule in module.modules():
                if isinstance(submodule, RepBiFPN_Conv):
                    submodule.switch_to_deploy()
        return self

    def fuse(self):
        """Fuse batch normalization layers for faster inference.
        
        Returns:
            Fused RepBiFPN module
        """
        return self.switch_to_deploy()


class AFPN_Attention(nn.Module):
    """Adaptive attention module for AFPN.
    
    This module implements dynamic feature attention for AFPN, allowing the network
    to adaptively focus on important features across different scales.
    """

    def __init__(self, channels):
        """Initialize AFPN attention module.
        
        Args:
            channels: Number of input channels
        """
        super().__init__()
        self.channels = channels
        
        # Channel attention
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 4, 1),
            nn.SiLU(),
            nn.Conv2d(channels // 4, channels, 1),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """Forward pass through AFPN attention module.
        
        Args:
            x: Input feature map
            
        Returns:
            Attention-weighted feature map
        """
        # Channel attention
        channel_weights = self.channel_attn(x)
        x = x * channel_weights
        
        # Spatial attention
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        spatial_input = torch.cat([max_pool, avg_pool], dim=1)
        spatial_weights = self.spatial_attn(spatial_input)
        x = x * spatial_weights
        
        return x


class AFPN_Layer(nn.Module):
    """Adaptive Feature Pyramid Network layer.
    
    This layer implements AFPN with dynamic feature fusion and attention mechanisms.
    """

    def __init__(self, channels, num_levels=3):
        """Initialize AFPN layer.
        
        Args:
            channels: Number of channels for all feature levels
            num_levels: Number of feature levels (P2-P5)
        """
        super().__init__()
        self.channels = channels
        self.num_levels = num_levels

        # Attention modules for each level
        self.attention = nn.ModuleList()
        for _ in range(num_levels):
            self.attention.append(AFPN_Attention(channels))

        # Top-down pathway
        self.top_down_upsample = nn.ModuleList()
        self.top_down_conv = nn.ModuleList()
        self.top_down_fusion = nn.ModuleList()

        for i in range(num_levels - 1, 0, -1):
            # Upsample from higher level
            self.top_down_upsample.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, 1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.SiLU(),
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
            # Weighted fusion
            self.top_down_fusion.append(BiFPN_Weighted_Fusion(num_inputs=2))

        # Bottom-up pathway
        self.bottom_up_downsample = nn.ModuleList()
        self.bottom_up_conv = nn.ModuleList()
        self.bottom_up_fusion = nn.ModuleList()

        for i in range(num_levels - 1):
            # Downsample from lower level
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
            # Weighted fusion
            if i == 0:
                self.bottom_up_fusion.append(BiFPN_Weighted_Fusion(num_inputs=2))
            else:
                self.bottom_up_fusion.append(BiFPN_Weighted_Fusion(num_inputs=3))

    def forward(self, inputs):
        """Forward pass through AFPN layer.
        
        Args:
            inputs: List of feature maps [P2, P3, P4, P5]
            
        Returns:
            List of fused feature maps [P2_out, P3_out, P4_out, P5_out]
        """
        # Apply attention to input features
        attended_inputs = []
        for i, x in enumerate(inputs):
            attended_inputs.append(self.attention[i](x))
        
        if self.num_levels == 4:
            P2, P3, P4, P5 = attended_inputs
        else:
            P3, P4, P5 = attended_inputs
            P2 = None

        # Top-down pathway
        td_P5 = P5
        
        # P5 -> P4
        td_P5_upsampled = self.top_down_upsample[0](td_P5)
        td_P4 = self.top_down_fusion[0]([P4, td_P5_upsampled])
        td_P4 = self.top_down_conv[0](td_P4)

        # P4 -> P3
        td_P4_upsampled = self.top_down_upsample[1](td_P4)
        td_P3 = self.top_down_fusion[1]([P3, td_P4_upsampled])
        td_P3 = self.top_down_conv[1](td_P3)

        # P3 -> P2 (if P2 exists)
        if self.num_levels == 4:
            td_P3_upsampled = self.top_down_upsample[2](td_P3)
            td_P2 = self.top_down_fusion[2]([P2, td_P3_upsampled])
            td_P2 = self.top_down_conv[2](td_P2)

        # Bottom-up pathway
        if self.num_levels == 4:
            bu_P2 = td_P2
            # P2 -> P3
            bu_P2_downsampled = self.bottom_up_downsample[0](bu_P2)
            bu_P3 = self.bottom_up_fusion[0]([P3, td_P3, bu_P2_downsampled])
            bu_P3 = self.bottom_up_conv[0](bu_P3)
        else:
            bu_P3 = td_P3

        # P3 -> P4
        bu_P3_downsampled = self.bottom_up_downsample[-2](bu_P3)
        bu_P4 = self.bottom_up_fusion[-2]([P4, td_P4, bu_P3_downsampled])
        bu_P4 = self.bottom_up_conv[-2](bu_P4)

        # P4 -> P5
        bu_P4_downsampled = self.bottom_up_downsample[-1](bu_P4)
        bu_P5 = self.bottom_up_fusion[-1]([P5, td_P5, bu_P4_downsampled])
        bu_P5 = self.bottom_up_conv[-1](bu_P5)

        # Apply attention to output features
        outputs = []
        if self.num_levels == 4:
            outputs = [bu_P2, bu_P3, bu_P4, bu_P5]
        else:
            outputs = [bu_P3, bu_P4, bu_P5]
        
        attended_outputs = []
        for i, x in enumerate(outputs):
            attended_outputs.append(self.attention[i](x))

        return attended_outputs


class AFPN(nn.Module):
    """Complete Adaptive Feature Pyramid Network module.
    
    This module implements AFPN with attention mechanisms for improved feature fusion.
    """

    def __init__(self, in_channels, out_channels=256, num_layers=2, num_levels=3):
        """Initialize AFPN module.
        
        Args:
            in_channels: List of input channels [C2, C3, C4, C5] or [C3, C4, C5]
            out_channels: Output channel dimension for all levels
            num_layers: Number of AFPN layers
            num_levels: Number of feature levels
        """
        super().__init__()
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.num_levels = num_levels

        # Initial projection layers
        self.projections = nn.ModuleList()
        for in_ch in in_channels:
            self.projections.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.SiLU(),
                )
            )

        # AFPN layers
        self.afpn_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.afpn_layers.append(AFPN_Layer(channels=out_channels, num_levels=num_levels))

    def forward(self, inputs):
        """Forward pass through AFPN module.
        
        Args:
            inputs: List of input feature maps from backbone
            
        Returns:
            List of enhanced feature maps after AFPN fusion
        """
        # Project all inputs to common channel dimension
        projected = []
        for i, projection in enumerate(self.projections):
            projected.append(projection(inputs[i]))

        # Apply AFPN layers
        features = projected
        for afpn_layer in self.afpn_layers:
            features = afpn_layer(features)

        return features
