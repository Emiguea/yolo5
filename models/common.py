# Ultralytics YOLOv5 🚀, AGPL-3.0 license
"""Common modules."""

import math
import warnings
from functools import wraps
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.cuda import amp


def check_version(current="0.0.0", minimum="0.0.0", name="version "):
    """Check version vs minimum required version."""
    current, minimum = (Path(x).stem for x in (current, minimum))
    result = current.split(".") >= minimum.split(".")
    return result


def autopad(k, p=None, d=1):
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1  # actual kernel-size
    if p is None:
        p = k // 2  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""

    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Apply convolution and activation without batch normalization."""
        return self.act(self.conv(x))


class DWConv(Conv):
    """Depth-wise convolution."""

    def __init__(self, c1, c2, k=1, s=1, d=1, act=True):
        """Initialize depth-wise convolution."""
        super().__init__(c1, c2, k, s, g=math.gcd(c1, c2), d=d, act=act)


class DWConvTranspose2d(nn.ConvTranspose2d):
    """Depth-wise transpose convolution."""

    def __init__(self, c1, c2, k=1, s=1, p1=0, p2=0):
        """Initialize depth-wise transpose convolution."""
        super().__init__(c1, c2, k, s, p1, p2, groups=math.gcd(c1, c2))


class ChannelAttention(nn.Module):
    """Channel-attention module."""

    def __init__(self, channels: int) -> None:
        """Initialize channel attention module."""
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through channel attention module."""
        return x * self.act(self.fc(self.pool(x)))


class SpatialAttention(nn.Module):
    """Spatial-attention module."""

    def __init__(self, kernel_size=7):
        """Initialize spatial attention module."""
        super().__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        """Forward pass through spatial attention module."""
        return x * self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, c1, kernel_size=7):
        """Initialize CBAM with given input channels and kernel size."""
        super().__init__()
        self.channel_attention = ChannelAttention(c1)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        """Forward pass through CBAM module."""
        return self.spatial_attention(self.channel_attention(x))


class SimAM(nn.Module):
    """SimAM: A Simple, Parameter-Free Attention Module for Convolutional Neural Networks.
    
    Reference: https://arxiv.org/abs/2107.00470
    
    Key advantages for small object detection:
    1. Parameter-free design - no additional trainable parameters
    2. 3D attention weights - both channel and spatial dimensions
    3. Statistical-based - enhances features that differ from the mean
    4. Small object friendly - small objects often appear as "outliers" in feature maps
    
    Args:
        e_lambda: coefficient λ in Eqn (5), default 1e-4
    """

    def __init__(self, e_lambda=1e-4):
        """Initialize SimAM attention module."""
        super().__init__()
        self.activation = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        """Forward pass through SimAM attention module.
        
        The formula for attention weight calculation:
            y = (x - μ)² / (4 * (σ² + λ)) + 0.5
        
        Where:
            μ: mean value of each channel
            σ²: variance of each channel
            λ: e_lambda parameter for numerical stability
        
        Args:
            x: input feature tensor [N, C, H, W]
        
        Returns:
            attended feature tensor with same shape as input
        """
        b, c, h, w = x.size()
        n = h * w - 1

        x_mean = x.mean(dim=[2, 3], keepdim=True)
        x_minus_mu_square = (x - x_mean).pow(2)

        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5

        return x * self.activation(y)


class Concat(nn.Module):
    """Concatenate a list of tensors along dimension."""

    def __init__(self, dimension=1):
        """Initialize concatenation module."""
        super().__init__()
        self.d = dimension

    def forward(self, x):
        """Forward pass through concatenation module."""
        return torch.cat(x, self.d)


class AutoShape(nn.Module):
    """YOLOv5 input-robust model wrapper for passing cv2/np/PIL/torch inputs."""

    conf = 0.25  # NMS confidence threshold
    iou = 0.45  # NMS IoU threshold
    agnostic = False  # NMS class-agnostic
    multi_label = False  # NMS multiple labels per box
    classes = None  # (optional list) filter by class, i.e. = [0, 15, 16] for COCO persons, cats and dogs
    max_det = 1000  # maximum number of detections per image
    _amp = False  # Automatic Mixed Precision (AMP) inference

    def __init__(self, model, verbose=True):
        """Initialize AutoShape with given model and verbosity."""
        super().__init__()
        if verbose:
            print("Adding AutoShape... ")
        self.dmb = isinstance(model, nn.DataParallel)  # is DataParallel or DistributedDataParallel
        self.model = model.module if self.dmb else model
        self.verbose = verbose

    @amp.autocast(enabled=False)
    def forward(self, imgs, size=640, augment=False, profile=False):
        """Forward pass through AutoShape, supporting various input formats."""
        p = next(self.model.parameters())  # for device and type
        if isinstance(imgs, torch.Tensor):  # torch
            with amp.autocast(enabled=p.device.type != "cpu"):
                return self.model(imgs.to(p.device).type_as(p), augment=augment)  # inference

        # Pre-process
        n, imgs = (len(imgs), imgs) if isinstance(imgs, list) else (1, [imgs])  # number of images, list of images
        shape0, shape1, files = [], [], []  # image and inference shapes, filenames
        for i, im in enumerate(imgs):
            f = f"image{i}"  # filename
            if isinstance(im, str):  # filename or uri
                im, f = (
                    np.asarray(Image.open(requests.get(im, stream=True).raw if im.startswith("http") else im).convert("RGB")),
                    im,
                )
            if isinstance(im, np.ndarray):  # numpy
                im = Image.fromarray(im)  # to PIL
            if isinstance(im, Image.Image):  # PIL Image
                if self.verbose:
                    files.append(Path(f))
                im = np.asarray(im)  # to numpy
                if im.shape[0] < 5:  # image in CHW
                    im = im.transpose((1, 2, 0))  # reverse dataloader .transpose(2, 0, 1)
                im = im[:, :, :3] if im.ndim == 3 else np.tile(im[:, :, None], 3)  # enforce 3ch input
                s = im.shape[:2]  # HWC
                shape0.append(s)  # image shape
                g = size / max(s)  # gain
                shape1.append([y * g for y in s])
                imgs[i] = im if im.data.contiguous else np.ascontiguousarray(im)  # update
            else:
                raise TypeError(f"WARNING ⚠️ {type(im)} is not supported. Allowed types are: {self.__doc__}")
        shape1 = [make_divisible(x, int(self.stride.max())) for x in np.stack(shape1, 0).max(0)]  # inference shape
        x = [letterbox(im, new_shape=shape1, auto=False)[0] for im in imgs]  # pad
        x = np.stack(x, 0) if n > 1 else x[0][None]  # stack
        x = np.ascontiguousarray(x.transpose((0, 3, 1, 2)))  # BHWC to BCHW
        x = torch.from_numpy(x).to(p.device).type_as(p) / 255  # uint8 to fp16/32

        with amp.autocast(enabled=p.device.type != "cpu"):
            # Inference
            y = self.model(x, augment=augment)[0]  # inference

            # Post-process
            y = non_max_suppression(
                y if self._amp else y.float(),
                conf_thres=self.conf,
                iou_thres=self.iou,
                classes=self.classes,
                agnostic=self.agnostic,
                multi_label=self.multi_label,
                max_det=self.max_det,
            )

            # Rescale boxes from img_size to im0 size
            for i in range(n):
                y[i][:, :4] = scale_coords(shape1, y[i][:, :4], shape0[i])

            return Detections(imgs, y, files, self.names, x.shape)


class Detections:
    """YOLOv5 detections class for inference results."""

    def __init__(self, imgs, pred, files, names=None, shape=None):
        """Initialize Detections object with given parameters."""
        super().__init__()
        d = pred[0].device  # device
        gn = [torch.tensor([*[im.shape[i] for i in [1, 0, 1, 0]], 1.0, 1.0], device=d) for im in imgs]  # normalizations
        self.imgs = imgs  # list of images as numpy arrays
        self.pred = pred  # list of tensors pred[0] = (xyxy, conf, cls)
        self.names = names  # class names
        self.files = files  # image filenames
        self.xyxy = pred  # xyxy pixels
        self.xywh = [xyxy2xywh(x) for x in pred]  # xywh pixels
        self.xyxyn = [x / g for x, g in zip(self.xyxy, gn)]  # xyxy normalized
        self.xywhn = [x / g for x, g in zip(self.xywh, gn)]  # xywh normalized
        self.n = len(self.pred)  # number of images (batch size)
        self.t = tuple((torch.tensor(shape, device=d)[2:] / 640) * 1e3)  # inference time (ms) per image

    def display(self, pprint=False, show=False, save=False, crop=False, render=False, labels=True, save_dir=Path("")):
        """Display YOLOv5 detections with various options."""
        crops = []
        for i, (im, pred) in enumerate(zip(self.imgs, self.pred)):
            s = f"image {i + 1}/{len(self.pred)}: {im.shape[0]}x{im.shape[1]} "
            if pred is not None:
                for c in pred[:, -1].unique():
                    n = (pred[:, -1] == c).sum()  # detections per class
                    s += f"{n} {self.names[int(c)]}{'s' * (n > 1)}, "  # add to string
                if show or save or render or crop:
                    annotator = Annotator(im, example=str(self.names))
                    for *box, conf, cls in reversed(pred):  # xyxy, confidence, class
                        label = f"{self.names[int(cls)]} {conf:.2f}"
                        if crop:
                            crops.append(
                                {
                                    "box": box,
                                    "conf": conf,
                                    "cls": cls,
                                    "label": label,
                                    "im": Image.fromarray(im[int(box[1]) : int(box[3]), int(box[0]) : int(box[2])]),
                                }
                            )
                        else:
                            annotator.box_label(box, label if labels else "", color=colors(cls))
                    im = annotator.im
            else:
                s += "(no detections)"

            im = Image.fromarray(im.astype(np.uint8)) if isinstance(im, np.ndarray) else im  # from np
            if pprint:
                print(s.rstrip(", "))
            if show:
                im.show(self.files[i])  # show
            if save:
                f = self.files[i]
                im.save(save_dir / f)  # save
                if self.verbose:
                    print(f"Saved {save_dir / f}")
            if render:
                self.imgs[i] = np.asarray(im)
        if crop:
            return crops

    def print(self):
        """Print detection results to console."""
        self.display(pprint=True)

    def show(self, labels=True):
        """Show detection results on images."""
        self.display(show=True, labels=labels)

    def save(self, labels=True, save_dir="runs/detect/exp"):
        """Save detection results to directory."""
        save_dir = increment_path(save_dir, exist_ok=not self.verbose)  # increment run
        save_dir.mkdir(parents=True, exist_ok=True)
        self.display(save=True, labels=labels, save_dir=save_dir)

    def crop(self, save=True, save_dir="runs/detect/exp/crops", labels=True):
        """Crop detection results and optionally save to directory."""
        save_dir = increment_path(save_dir, exist_ok=not self.verbose)  # increment run
        save_dir.mkdir(parents=True, exist_ok=True) if save else None
        return self.display(crop=True, save=save, labels=labels, save_dir=save_dir)

    def render(self, labels=True):
        """Render detection results on images and return the rendered images."""
        self.display(render=True, labels=labels)
        return self.imgs

    def pandas(self):
        """Return detections as pandas DataFrames, i.e. print(results.pandas().xyxy[0])."""
        import pandas as pd

        new = [[], [], [], []]  # xyxy, xywh, xyxyn, xywhn
        for a in (self.xyxy, self.xywh, self.xyxyn, self.xywhn):
            for i, im in enumerate(a):
                x = im.cpu().numpy() if im is not None else im
                c = self.names if len(self.names) == x.shape[0] else [self.names[int(j)] for j in x[:, -1]] if len(self.names) > max(x[:, -1]) else [f"class{int(j)}" for j in x[:, -1]]
                new[0].append(
                    pd.DataFrame(
                        x,
                        columns=["xmin", "ymin", "xmax", "ymax", "confidence", "class"],
                    ).astype(
                        {
                            "xmin": float,
                            "ymin": float,
                            "xmax": float,
                            "ymax": float,
                            "confidence": float,
                            "class": int,
                        }
                    )
                )
                new[0][-1]["name"] = c
        return pd.DataFrame(
            {"xyxy": new[0], "xywh": new[1], "xyxyn": new[2], "xywhn": new[3]}
        )


class Proto(nn.Module):
    """YOLOv5 mask Proto module for segmentation models."""

    def __init__(self, c1, c_=256, c2=32):
        """Initialize YOLOv5 mask Proto module with given arguments."""
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """Forward pass through Proto module."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        """Initialize bottleneck with given arguments."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass through bottleneck."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize CSP bottleneck with given arguments."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through CSP bottleneck."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3 module with given arguments."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through C3 module."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3x module with given arguments."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(CrossConv(c_, c_, 3, 1, g, 1.0, shortcut) for _ in range(n)))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR module with given arguments."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3SPP(C3):
    """C3 module with SPP()."""

    def __init__(self, c1, c2, k=(5, 9, 13), n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3SPP module with given arguments."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = SPP(c_, c_, k)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with given arguments."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize SPP module with given arguments."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """Forward pass through SPP module."""
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # suppress torch 1.9.0 max_pool2d() warning
            return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """Initialize SPPF module with given arguments (equivalent to SPP(k=(5, 9, 13)))."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through SPPF module."""
        x = self.cv1(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # suppress torch 1.9.0 max_pool2d() warning
            y1 = self.m(x)
            y2 = self.m(y1)
            return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class Focus(nn.Module):
    """Focus wh information into c-space."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        """Initialize Focus module with given arguments."""
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k, s, p, g, act=act)

    def forward(self, x):
        """Forward pass through Focus module."""
        return self.conv(torch.cat((x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]), 1))


class GhostConv(nn.Module):
    """Ghost Convolution https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        """Initialize Ghost Convolution module with given arguments."""
        super().__init__()
        c_ = c2 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, k, s, None, g, act=act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, act=act)

    def forward(self, x):
        """Forward pass through Ghost Convolution module."""
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=3, s=1):
        """Initialize Ghost Bottleneck module with given arguments."""
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False))
            if s != 1 or c1 != c2
            else nn.Identity()
        )

    def forward(self, x):
        """Forward pass through Ghost Bottleneck module."""
        return self.conv(x) + self.shortcut(x)


class Contract(nn.Module):
    """Contract width-height into channels, i.e. x(1,64,80,80) to x(1,256,40,40)."""

    def __init__(self, gain=2):
        """Initialize Contract module with given gain."""
        super().__init__()
        self.gain = gain

    def forward(self, x):
        """Forward pass through Contract module."""
        self.n, self.c, self.h, self.w = x.size()
        s = self.gain  # stride
        x = x.view(self.n, self.c, self.h // s, s, self.w // s, s)  # view
        x = x.permute(0, 3, 5, 1, 2, 4).contiguous()  # permute
        return x.view(self.n, -1, self.h // s, self.w // s)


class Expand(nn.Module):
    """Expand channels into width-height, i.e. x(1,64,80,80) to x(1,16,160,160)."""

    def __init__(self, gain=2):
        """Initialize Expand module with given gain."""
        super().__init__()
        self.gain = gain

    def forward(self, x):
        """Forward pass through Expand module."""
        self.n, self.c, self.h, self.w = x.size()
        s = self.gain
        x = x.view(self.n, s, s, self.c // (s * s), self.h, self.w)  # view
        x = x.permute(0, 3, 4, 1, 5, 2).contiguous()  # permute
        return x.view(self.n, self.c // (s * s), self.h * s, self.w * s)


class Concat(nn.Module):
    """Concatenate a list of tensors along dimension."""

    def __init__(self, dimension=1):
        """Initialize Concat module with given dimension."""
        super().__init__()
        self.d = dimension

    def forward(self, x):
        """Forward pass through Concat module."""
        return torch.cat(x, self.d)


class DetectMultiBackend(nn.Module):
    """YOLOv5 MultiBackend class for python inference on various backends."""

    def __init__(self, weights="yolov5s.pt", device=torch.device("cpu"), dnn=False, data=None, fp16=False):
        """Initialize DetectMultiBackend with given parameters."""
        from models.experimental import attempt_load  # scoped to avoid circular import

        super().__init__()
        w = str(weights[0] if isinstance(weights, list) else weights)
        pt, jit, onnx, xml, engine, coreml, saved_model, pb, tflite, edgetpu, tfjs, paddle = self._model_type(w)
        fp16 &= pt or jit or onnx or engine  # FP16
        nhwc = coreml or saved_model or pb or tflite or edgetpu  # BHWC formats (vs torch BCWH)
        stride = 32  # default stride
        cuda = torch.cuda.is_available() and device.type != "cpu"  # use CUDA
        if not (pt or jit or onnx or xml or engine or nn.Module):
            # Download shape
            imgsz = (1, 3, 640, 640)  # BCHW (batch, channel, height, width)
            f = Path(w)
            if f.is_file():
                w = attempt_load(w if pt else f, device=device)  # download PyTorch model
            else:
                from hubconf import custom

                w = custom(path_or_model=f.replace(".pt", "") + ".pt")  # custom model
            pt = True

        if pt:  # PyTorch
            model = attempt_load(weights if isinstance(weights, list) else w, device=device)
            stride = max(int(model.stride.max()), 32)  # model stride
            names = model.module.names if hasattr(model, "module") else model.names  # get class names
            model.half() if fp16 else model.float()
            self.model = model  # explicitly assign for to(), cpu(), cuda(), half()
        elif jit:  # TorchScript
            LOGGER.info(f"Loading {w} for TorchScript inference...")
            extra_files = {"config.txt": ""}  # model metadata
            model = torch.jit.load(w, _extra_files=extra_files, map_location=device)
            model.half() if fp16 else model.float()
            if extra_files["config.txt"]:  # load metadata dict
                d = json.loads(extra_files["config.txt"])
                stride, names = int(d["stride"]), d["names"]
        elif dnn:  # ONNX OpenCV DNN
            LOGGER.info(f"Loading {w} for ONNX OpenCV DNN inference...")
            check_requirements("opencv-python>=4.5.4")
            import cv2

            net = cv2.dnn.readNetFromONNX(w)
        elif onnx:  # ONNX Runtime
            LOGGER.info(f"Loading {w} for ONNX Runtime inference...")
            check_requirements("onnxruntime-gpu" if cuda and is_colab() else "onnxruntime")
            import onnxruntime

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda else ["CPUExecutionProvider"]
            session = onnxruntime.InferenceSession(w, providers=providers)
            output_names = [x.name for x in session.get_outputs()]
            meta = session.get_modelmeta().custom_metadata_map  # metadata
            if "stride" in meta:
                stride, names = int(meta["stride"]), eval(meta["names"])
        elif xml:  # OpenVINO
            LOGGER.info(f"Loading {w} for OpenVINO inference...")
            check_requirements("openvino>=2023.0")  # requires openvino>=2023.0
            from openvino.runtime import Core

            core = Core()
            net = core.read_model(model=w, weights=Path(w).with_suffix(".bin"))
            if fp16 and core.available_devices[0].upper() == "GPU":
                net.to(torch.float16)
            executable = core.compile_model(model=net, device_name="AUTO")
            output_layer = executable.outputs[0]
        elif engine:  # TensorRT
            LOGGER.info(f"Loading {w} for TensorRT inference...")
            import tensorrt as trt  # https://developer.nvidia.com/nvidia-tensorrt-download

            check_version(trt.__version__, "7.0.0", hard=True)  # require tensorrt>=7.0.0
            if device.type == "cpu":
                device = torch.device("cuda:0")
            Binding = namedtuple("Binding", ("name", "dtype", "shape", "data", "ptr"))
            logger = trt.Logger(trt.Logger.INFO)
            with open(w, "rb") as f, trt.Runtime(logger) as runtime:
                engine = runtime.deserialize_cuda_engine(f.read())
            context = engine.create_execution_context()
            bindings = OrderedDict()
            output_names = []
            for i in range(engine.num_bindings):
                name = engine.get_binding_name(i)
                dtype = trt.nptype(engine.get_binding_dtype(i))
                if engine.binding_is_input(i):
                    if -1 in tuple(engine.get_binding_shape(i)):  # dynamic
                        context.set_binding_shape(i, tuple(imgsz))
                    imgsz = tuple(context.get_binding_shape(i))
                else:
                    output_names.append(name)
                bindings[name] = Binding(name, dtype, tuple(context.get_binding_shape(i)), torch.empty(tuple(context.get_binding_shape(i)), dtype=torch.float32, device=device), 0)
            batch_size = imgsz[0]
        elif coreml:  # CoreML
            LOGGER.info(f"Loading {w} for CoreML inference...")
            import coremltools as ct

            model = ct.models.MLModel(w)
        elif saved_model:  # TensorFlow SavedModel
            LOGGER.info(f"Loading {w} for TensorFlow SavedModel inference...")
            import tensorflow as tf

            keras = False  # assume TF1 saved_model
            model = tf.keras.models.load_model(w) if keras else tf.saved_model.load(w)
        elif pb:  # GraphDef https://www.tensorflow.org/guide/migrate#a_graphpb_or_graphdef
            LOGGER.info(f"Loading {w} for TensorFlow GraphDef inference...")
            import tensorflow as tf

            def wrap_frozen_graph(gd, inputs, outputs):
                """Wrap frozen graph for inference."""
                x = tf.compat.v1.wrap_function(lambda: tf.compat.v1.import_graph_def(gd, name=""), [])  # wrapped
                ge = x.graph.as_graph_element
                return x.prune(
                    tf.nest.map_structure(ge, inputs),
                    tf.nest.map_structure(ge, outputs),
                )

            gd = tf.Graph().as_graph_def()
            with open(w, "rb") as f:
                gd.ParseFromString(f.read())
            frozen_func = wrap_frozen_graph(gd, inputs="x:0", outputs="Identity:0")
        elif tflite:  # TFLite
            LOGGER.info(f"Loading {w} for TensorFlow Lite inference...")
            try:
                import tensorflow as tf

                interpreter = tf.lite.Interpreter(model_path=w)  # load TFLite model
                interpreter.allocate_tensors()  # allocate
            except Exception:  # https://www.tensorflow.org/lite/guide/python
                check_requirements("tflite_runtime")
                import tflite_runtime.interpreter as tflite

                interpreter = tflite.Interpreter(model_path=w)
                interpreter.allocate_tensors()  # allocate
            input_details = interpreter.get_input_details()  # inputs
            output_details = interpreter.get_output_details()  # outputs
        elif edgetpu:  # EdgeTPU
            LOGGER.info(f"Loading {w} for EdgeTPU inference...")
            try:
                import tensorflow as tf

                delegate = [tf.lite.experimental.load_delegate("libedgetpu.so.1")]
                interpreter = tf.lite.Interpreter(model_path=w, experimental_delegates=delegate)
            except Exception:  # https://coral.ai/docs/edgetpu/tflite-python/#update-existing-tf-lite-code-for-the-edge-tpu
                check_requirements("tflite_runtime")
                import tflite_runtime.interpreter as tflite
                import platform

                EDGETPU_SHARED_LIB = {
                    "Linux": "libedgetpu.so.1",
                    "Windows": "edgetpu.dll",
                    "Darwin": "libedgetpu.1.dylib",
                }[platform.system()]
                delegate = [tflite.load_delegate(EDGETPU_SHARED_LIB, {})]
                interpreter = tflite.Interpreter(model_path=w, experimental_delegates=delegate)
            interpreter.allocate_tensors()  # allocate
            input_details = interpreter.get_input_details()  # inputs
            output_details = interpreter.get_output_details()  # outputs
        elif tfjs:  # TensorFlow.js
            LOGGER.info(f"Loading {w} for TensorFlow.js inference...")
            check_requirements(("tensorflowjs",))
            import tensorflowjs as tfjs

            model = tfjs.converters.load_keras_model(w)
        elif paddle:  # PaddlePaddle
            LOGGER.info(f"Loading {w} for PaddlePaddle inference...")
            check_requirements("paddlepaddle")
            import paddle

            model = paddle.jit.load(w)
        else:
            raise TypeError(f"ERROR: {w} is not a supported model format.")

        # class names
        if "names" not in locals():
            names = (
                yaml_load(data)["names"]
                if data
                else [f"class{i}" for i in range(999)]
            )
        if "names" not in locals():
            names = (
                yaml_load(data)["names"]
                if data
                else [f"class{i}" for i in range(999)]
            )

        self.__dict__.update(locals())  # assign all variables to self

    def forward(self, im, augment=False, visualize=False):
        """Forward pass through MultiBackend model."""
        b, ch, h, w = im.shape  # batch, channels, height, width
        if self.fp16 and im.dtype != torch.float16:
            im = im.half()  # to FP16
        if self.nhwc:
            im = im.permute(0, 2, 3, 1)  # torch BCHW to numpy BHWC shape(1,320,192,3)

        if self.pt or self.jit:
            y = self.model(im, augment=augment, visualize=visualize) if augment or visualize else self.model(im)
        elif self.onnx:
            im = im.cpu().numpy()  # torch to numpy
            y = self.session.run(self.output_names, {self.session.get_inputs()[0].name: im})
        elif self.xml:
            im = im.cpu().numpy()
            y = list(self.executable(im)[self.output_layer].values())[0]
        elif self.engine:
            if self.imgsz != im.shape:
                self.imgsz = im.shape
                self.context.set_binding_shape(0, tuple(im.shape))
            self.bindings["images"].data = im
            self.context.execute_v2(list(self.binding_addrs.values()))
            y = [data.data for data in self.bindings.values()][1:]
        elif self.coreml:
            im = im.cpu().numpy()
            im = Image.fromarray((im[0] * 255).astype(np.uint8))
            y = self.model.predict({"image": im})
            if isinstance(y, (list, tuple)):
                y = y[0]
        elif self.saved_model or self.pb:
            im = im.cpu().numpy()
            if self.nhwc:
                im = im.transpose(0, 2, 3, 1)  # BCHW to BHWC
            y = self.frozen_func(x=tf.constant(im)) if self.pb else self.model(im)
        elif self.tflite or self.edgetpu:
            im = im.cpu().numpy()
            if self.nhwc:
                im = im.transpose(0, 2, 3, 1)
            self.interpreter.set_tensor(self.input_details[0]["index"], im)
            self.interpreter.invoke()
            y = [self.interpreter.get_tensor(x["index"]) for x in self.output_details]
        elif self.tfjs:
            im = im.cpu().numpy()
            y = self.model.predict(im, verbose=False)
        elif self.paddle:
            im = im.cpu().numpy()
            y = self.model(im)[0].numpy()

        if isinstance(y, (list, tuple)):
            return self.from_numpy(y[0]) if len(y) == 1 else [self.from_numpy(x) for x in y]
        else:
            return self.from_numpy(y)

    def from_numpy(self, x):
        """Convert numpy array to tensor."""
        return torch.tensor(x).to(self.device) if isinstance(x, np.ndarray) else x

    @staticmethod
    def _model_type(p="path/to/model.pt"):
        """Return model type from path."""
        from pathlib import Path

        suffixes = [".pt", ".torchscript", ".onnx", ".xml", ".engine", ".mlmodel", ".saved_model", ".pb", ".tflite", "_edgetpu.tflite", "_web_model", ""]
        models = ["pt", "jit", "onnx", "xml", "engine", "coreml", "saved_model", "pb", "tflite", "edgetpu", "tfjs", "paddle"]
        p = Path(str(p).replace("'", ""))  # sanitize
        s = p.suffix.lower()
        if s == "" and p.is_dir():
            for i, x in enumerate(suffixes):
                if x in str(p).lower():
                    s = x
                    break
        if s == ".pt":
            from ultralytics import YOLO

            try:
                YOLO(p)
                return [False] * len(models)
            except Exception:
                pass
        return [s == x for x in suffixes]


class AutoShape(nn.Module):
    """YOLOv5 input-robust model wrapper for passing cv2/np/PIL/torch inputs."""

    def __init__(self, model):
        """Initialize AutoShape with given model."""
        super().__init__()
        self.model = model.eval()

    def forward(self, imgs, size=640, augment=False, profile=False):
        """Forward pass through AutoShape, supporting various input formats."""
        return self.model(imgs, augment=augment, profile=profile)


class Ensemble(nn.ModuleList):
    """Ensemble of models."""

    def __init__(self):
        """Initialize Ensemble model."""
        super().__init__()

    def forward(self, x, augment=False, profile=False):
        """Forward pass through Ensemble model."""
        y = [module(x, augment, profile)[0] for module in self]
        y = torch.cat(y, 1)  # nms ensemble
        return y, None


def attempt_load(weights, device=None, inplace=True, fuse=True):
    """Load/attempt to download model weights from local file or url."""
    from models.yolo import Detect, Model

    if device is None:
        device = select_device("cpu")

    model = Ensemble()
    for w in weights if isinstance(weights, list) else [weights]:
        ckpt = torch.load(attempt_download(w), map_location=device)  # load
        ckpt = (ckpt.get("ema") or ckpt["model"]).to(device).float()  # FP32 model

        # Model compatibility updates
        if not hasattr(ckpt, "stride"):
            ckpt.stride = torch.tensor([32.0])
        if hasattr(ckpt, "names") and isinstance(ckpt.names, (list, tuple)):
            ckpt.names = dict(enumerate(ckpt.names))  # convert to dict

        model.append(ckpt.fuse().eval() if fuse and hasattr(ckpt, "fuse") else ckpt.eval())  # model in eval mode

    # Module compatibility updates
    for m in model.modules():
        t = type(m)
        if t in (
            nn.Hardswish,
            nn.LeakyReLU,
            nn.ReLU,
            nn.ReLU6,
            nn.SiLU,
            Detect,
        ):
            m.inplace = inplace  # torch 1.7.0 compatibility
        elif t is nn.Upsample and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model
    if len(model) == 1:
        return model[-1]  # return model

    for k in "names", "stride":  # attach common attributes
        setattr(model, k, getattr(model[-1], k))
    model._modules = model._modules[str(len(model) - 1)]  # replace model with last model
    return model


def check_img_size(imgsz, s=32, floor=0):
    """Verify image size is a multiple of stride s in each dimension."""
    if isinstance(imgsz, int):  # integer i.e. img_size=640
        new_size = max(make_divisible(imgsz, int(s)), floor)
    else:  # list i.e. img_size=[640, 480]
        imgsz = list(imgsz)  # convert to list if tuple
        new_size = [max(make_divisible(x, int(s)), floor) for x in imgsz]
    if new_size != imgsz:
        LOGGER.warning(f"WARNING ⚠️ --img-size {imgsz} must be multiple of max stride {s}, updating to {new_size}")
    return new_size


def check_anchor_order(m):
    """Check anchor order against stride order for YOLOv5 Detect module m, and correct if necessary."""
    a = m.anchors.prod(-1).mean(-1).view(-1)  # mean anchor area per output layer
    da = a[-1] - a[0]  # delta a
    ds = m.stride[-1] - m.stride[0]  # delta s
    if da and (da.sign() != ds.sign()):  # same order
        m.anchors[:] = m.anchors.flip(0)


def check_yaml(file, suffix=(".yaml", ".yml")):
    """Search/download YAML file and check its existence, returning path or raising error."""
    if isinstance(file, str) and file.endswith(suffix):
        return file
    else:
        raise TypeError(f"ERROR: {file} must be *.yaml or *.yml")


def fuse_conv_and_bn(conv, bn):
    """Fuse Conv2d() and BatchNorm2d() layers."""
    fusedconv = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    ).requires_grad_(False)

    # Prepare filters
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fusedconv.weight.copy_(torch.mm(w_bn, w_conv).view(fusedconv.weight.shape))

    # Prepare spatial bias
    b_conv = torch.zeros(conv.weight.size(0), device=conv.weight.device) if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fusedconv.bias.copy_(torch.mm(w_bn, b_conv.reshape(-1, 1)).reshape(-1) + b_bn)

    return fusedconv


def model_info(model, verbose=False, img_size=640):
    """Model information.

    Inputs:
        model: YOLOv5 model.
        verbose: verbosity.
        img_size: input image size.
    """
    n_p = sum(x.numel() for x in model.parameters())  # number parameters
    n_g = sum(x.numel() for x in model.parameters() if x.requires_grad)  # number gradients
    if verbose:
        print(f"{'layer':>5} {'name':>40} {'gradient':>9} {'parameters':>12} {'shape':>20} {'mu':>10} {'sigma':>10}")
        for i, (name, p) in enumerate(model.named_parameters()):
            name = name.replace("module_list.", "")
            print(
                "%5g %40s %9s %12g %20s %10.3g %10.3g"
                % (i, name, p.requires_grad, p.numel(), list(p.shape), p.mean(), p.std())
            )

    try:  # FLOPs
        from thop import profile

        stride = max(int(model.stride.max()), 32) if hasattr(model, "stride") else 32
        im = torch.empty((1, 3, stride, stride), device=next(model.parameters()).device)  # input
        flops = profile(deepcopy(model), inputs=(im,), verbose=False)[0] / 1e9 * 2  # stride GFLOPs
        img_size = img_size if isinstance(img_size, list) else [img_size, img_size]  # expand if int/float
        fs = ", %.1f GFLOPs" % (flops * img_size[0] / stride * img_size[1] / stride)  # 640x640 GFLOPs
    except (ImportError, Exception):
        fs = ""

    LOGGER.info(
        f"Model Summary: {len(list(model.modules()))} layers, {n_p} parameters, {n_g} gradients{fs}"
    )


def scale_img(img, ratio=1.0, same_shape=False, gs=32):
    """Scales and pads an img of HW shape, returning the scaled img."""
    if ratio == 1.0:
        return img
    h, w = img.shape[2:]
    s = (int(h * ratio), int(w * ratio))  # new size
    img = F.interpolate(img, size=s, mode="bilinear", align_corners=False)  # resize
    if not same_shape:  # pad/crop img
        h, w = (math.ceil(x * ratio / gs) * gs for x in (h, w))
    return F.pad(img, [0, w - s[1], 0, h - s[0]], value=0.447)  # value = imagenet mean


def copy_attr(a, b, include=(), exclude=()):
    """Copies attributes from object 'b' to object 'a', with options to include/exclude certain attributes."""
    for k, v in b.__dict__.items():
        if (len(include) and k not in include) or k.startswith("_") or k in exclude:
            continue
        else:
            setattr(a, k, v)


def time_sync():
    """Pytorch-accurate time."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.time()


def profile(input, ops, n=10, device=None):
    """Speed/memory profiling for a list of operations.

    Inputs:
        input: input tensor.
        ops: a list of operations.
        n: number of iterations.
        device: device to run on.

    Outputs:
        list of results for each operation.
    """
    if not isinstance(input, torch.Tensor):
        input = torch.zeros((1, 3, 640, 640), device=device)

    results = []
    for i, op in enumerate(ops):
        try:
            if isinstance(op, nn.Module):
                op = op.to(device)
                for p in op.parameters():
                    p.requires_grad = False
            elif not callable(op):
                raise TypeError(f"WARNING ⚠️ {type(op)} is not a valid operation")

            # Warmup
            for _ in range(3):
                _ = op(input)

            # Timed run
            t = time_sync()
            for _ in range(n):
                _ = op(input)
            results.append((time_sync() - t) / n * 1e3)  # ms per iteration

            # Parameters and FLOPs
            try:
                from thop import profile

                macs, params = profile(deepcopy(op), inputs=(input,), verbose=False)
            except Exception:
                macs, params = 0.0, sum(x.numel() for x in op.parameters() if hasattr(op, "parameters"))
            results[i] = (results[i], params, macs / 1e9 * 2)  # (ms, params, GFLOPs)
        except Exception as e:
            LOGGER.warning(f"WARNING ⚠️ Profiler failure: {e}")
            results.append((0.0, 0.0, 0.0))
    return results


def smart_inference_mode(torch_1_9=check_version(torch.__version__, "1.9.0")):
    """Applies torch.inference_mode() decorator if torch>=1.9.0 else torch.no_grad() decorator."""

    def decorate(fn):
        """Applies appropriate torch decorator for inference based on torch version."""
        return (torch.inference_mode if torch_1_9 else torch.no_grad)()(fn)

    return decorate


def smartCrossEntropyLoss(label_smoothing=0.0):
    """Returns a CrossEntropyLoss with optional label smoothing for torch>=1.10.0 else a standard loss."""
    if check_version(torch.__version__, "1.10.0"):
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        return nn.CrossEntropyLoss()


def torch_distributed_zero_first(local_rank: int):
    """Decorator to make all processes in distributed training wait for each local_master to do something.

    Usage:
        @torch_distributed_zero_first(local_rank)
        def func(...):
            ...
    """

    def decorator(fn):
        """Decorator making decorated function only execute in local_master process first."""

        @wraps(fn)
        def wrapper(*args, **kwargs):
            """Wrapper function for torch_distributed_zero_first decorator."""
            if local_rank not in [-1, 0]:
                dist.barrier()  # wait for local_rank 0
            result = fn(*args, **kwargs)
            if local_rank == 0:
                dist.barrier()  # let local_rank 0 catch up
            return result

        return wrapper

    return decorator


class Annotator:
    """YOLOv5 Annotator for drawing boxes and labels on images."""

    def __init__(self, im, line_width=None, font_size=None, font="Arial.ttf", pil=False, example="abc"):
        """Initialize Annotator with given image and annotation parameters."""
        assert im.data.contiguous, "Image not contiguous. Apply np.ascontiguousarray(im) to Annotator() input images."
        self.pil = pil or not is_ascii(example)
        if self.pil:
            self.im = im if isinstance(im, Image.Image) else Image.fromarray(im)
            self.draw = ImageDraw.Draw(self.im)
            self.font = check_pil_font(font=font, size=font_size or max(round(sum(self.im.size) / 2 * 0.035), 12))
            self.lw = line_width or max(round(sum(self.im.size) / 2 * 0.003), 2)  # line width
        else:  # cv2
            self.im = im
            self.lw = line_width or max(round(sum(im.shape) / 2 * 0.003), 2)  # line width
            self.font = cv2.FONT_HERSHEY_SIMPLEX
            self.ft = font_size or max(round(sum(im.shape) / 2 * 0.0035), 1)  # font thickness

    def box_label(self, box, label="", color=(128, 128, 128), txt_color=(255, 255, 255)):
        """Draw a labeled bounding box on the image."""
        if self.pil:
            self.draw.rectangle(box, width=self.lw, outline=color)  # box
            if label:
                w, h = self.draw.textsize(label, self.font)  # text width, height
                outside = box[1] - h >= 0  # label fits outside box
                self.draw.rectangle(
                    [box[0], box[1] - h if outside else box[1], box[0] + w + 1, box[1] + 1 if outside else box[1] + h + 1],
                    fill=color,
                )
                self.draw.text((box[0], box[1] - h if outside else box[1]), label, fill=txt_color, font=self.font)
        else:  # cv2
            p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
            cv2.rectangle(self.im, p1, p2, color, thickness=self.lw, lineType=cv2.LINE_AA)
            if label:
                tf = max(self.lw - 1, 1)  # font thickness
                w, h = cv2.getTextSize(label, 0, fontScale=self.lw / 3, thickness=tf)[0]  # text width, height
                outside = p1[1] - h >= 3
                p2 = p1[0] + w, p1[1] - h - 3 if outside else p1[1] + h + 3
                cv2.rectangle(self.im, p1, p2, color, -1, cv2.LINE_AA)  # filled
                cv2.putText(
                    self.im,
                    label,
                    (p1[0], p1[1] - 2 if outside else p1[1] + h + 2),
                    0,
                    self.lw / 3,
                    txt_color,
                    thickness=tf,
                    lineType=cv2.LINE_AA,
                )

    def rectangle(self, xy, fill=None, outline=None, width=1):
        """Draw a rectangle on the image."""
        if self.pil:
            self.draw.rectangle(xy, fill, outline, width)
        else:
            cv2.rectangle(self.im, (int(xy[0]), int(xy[1])), (int(xy[2]), int(xy[3])), outline, width)

    def text(self, xy, text, txt_color=(255, 255, 255)):
        """Draw text on the image."""
        if self.pil:
            self.draw.text(xy, text, fill=txt_color, font=self.font)
        else:
            tf = max(self.lw - 1, 1)  # font thickness
            cv2.putText(
                self.im,
                text,
                (int(xy[0]), int(xy[1])),
                0,
                self.lw / 3,
                txt_color,
                thickness=tf,
                lineType=cv2.LINE_AA,
            )

    @property
    def result(self):
        """Return the annotated image."""
        return np.asarray(self.im) if self.pil else self.im


def make_divisible(x, divisor):
    """Returns nearest x divisible by divisor."""
    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())  # to int
    return math.ceil(x / divisor) * divisor


def is_ascii(s=""):
    """Check if string is composed of ASCII characters only."""
    return len(s.encode().decode("ascii", "ignore")) == len(s)


def xyxy2xywh(x):
    """Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] where xy1=top-left, xy2=bottom-right."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2  # x center
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2  # y center
    y[..., 2] = x[..., 2] - x[..., 0]  # width
    y[..., 3] = x[..., 3] - x[..., 1]  # height
    return y


def xywh2xyxy(x):
    """Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2  # top left x
    y[..., 1] = x[..., 1] - x[..., 3] / 2  # top left y
    y[..., 2] = x[..., 0] + x[..., 2] / 2  # bottom right x
    y[..., 3] = x[..., 1] + x[..., 3] / 2  # bottom right y
    return y


def xywhn2xyxy(x, w=640, h=640, padw=0, padh=0):
    """Convert nx4 boxes from [x, y, w, h] normalized to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = w * (x[..., 0] - x[..., 2] / 2) + padw  # top left x
    y[..., 1] = h * (x[..., 1] - x[..., 3] / 2) + padh  # top left y
    y[..., 2] = w * (x[..., 0] + x[..., 2] / 2) + padw  # bottom right x
    y[..., 3] = h * (x[..., 1] + x[..., 3] / 2) + padh  # bottom right y
    return y


def xyxy2xywhn(x, w=640, h=640, clip=False, eps=0.0):
    """Convert nx4 boxes from [x1, y1, x2, y2] to [x, y, w, h] normalized where xy1=top-left, xy2=bottom-right."""
    if clip:
        clip_coords(x, (h, w), eps=eps)  # warning: inplace clip
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = ((x[..., 0] + x[..., 2]) / 2) / w  # x center
    y[..., 1] = ((x[..., 1] + x[..., 3]) / 2) / h  # y center
    y[..., 2] = (x[..., 2] - x[..., 0]) / w  # width
    y[..., 3] = (x[..., 3] - x[..., 1]) / h  # height
    return y


def xyn2xy(x, w=640, h=640, padw=0, padh=0):
    """Convert normalized segments into pixel segments, shape (n,2)."""
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[..., 0] = w * x[..., 0] + padw  # top left x
    y[..., 1] = h * x[..., 1] + padh  # top left y
    return y


def segment2box(segment, width=640, height=640):
    """Convert 1 segment label to 1 box label, applying inside-image constraint, i.e. (xy1, xy2, ...) to (xyxy)."""
    x, y = segment.T  # segment xy
    inside = (x >= 0) & (y >= 0) & (x <= width) & (y <= height)
    x, y = (
        x[inside],
        y[inside],
    )  # n, 2 segments inside image
    return (
        np.array([x.min(), y.min(), x.max(), y.max()], dtype=np.float32)
        if any(x)
        else np.zeros(4, dtype=np.float32)
    )


def segments2boxes(segments):
    """Convert segment labels to box labels, i.e. (cls, xy1, xy2, ...) to (cls, xywh)."""
    boxes = []
    for s in segments:
        x, y = s.T  # segment xy
        boxes.append([x.min(), y.min(), x.max(), y.max()])  # cls, xyxy
    return xyxy2xywh(np.array(boxes))  # cls, xywh


def resample_segments(segments, n=1000):
    """Resample a segment to n points (normalized).

    Inputs:
        segments: list of segment coordinates with shape (n,2).
        n: number of points to resample to.

    Outputs:
        list of resampled segment coordinates.
    """
    for i, s in enumerate(segments):
        s = np.concatenate((s, s[0:1, :]), axis=0)
        x = np.linspace(0, len(s) - 1, n)
        xp = np.arange(len(s))
        segments[i] = np.concatenate([np.interp(x, xp, s[:, i]) for i in range(2)]).reshape(2, -1).T  # segment xy
    return segments