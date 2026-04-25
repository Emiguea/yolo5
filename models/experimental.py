# Ultralytics YOLOv5 🚀, AGPL-3.0 license
"""Experimental modules."""

import math

import numpy as np
import torch
import torch.nn as nn

from models.common import Conv, DWConv


class Sum(nn.Module):
    """Weighted sum of 2 or more layers https://arxiv.org/abs/1911.09070."""

    def __init__(self, n, weight=False):
        """Initialize Sum module with n layers and optional weight."""
        super().__init__()
        self.weight = weight
        self.iter = range(n - 1)
        if weight:
            self.w = nn.Parameter(-torch.arange(1.0, n) / 2, requires_grad=True)

    def forward(self, x):
        """Forward pass through Sum module."""
        y = x[0]
        if self.weight:
            w = torch.sigmoid(self.w) * 2
            for i in self.iter:
                y = y + x[i + 1] * w[i]
        else:
            for i in self.iter:
                y = y + x[i + 1]
        return y


class MixConv2d(nn.Module):
    """Mixed Depth-wise Conv https://arxiv.org/abs/1907.09595."""

    def __init__(self, c1, c2, k=(1, 3), s=1, equal_ch=True):
        """Initialize MixConv2d module with given parameters."""
        super().__init__()
        n = len(k)
        i = torch.linspace(0, n - 1 + 1e-6, c2)
        j = i.floor().long()
        self.groups = [sum(j == i_) for i_ in range(n)]
        if equal_ch:
            i = torch.linspace(0, n - 1 + 1e-6, c2)
            j = i.floor().long()
            self.groups = [sum(j == i_) for i_ in range(n)]
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
        self.m = nn.ModuleList(
            nn.Conv2d(c1, g, k[i_], s, k[i_] // 2, groups=math.gcd(c1, g), bias=False)
            for i_, g in enumerate(self.groups)
        )

    def forward(self, x):
        """Forward pass through MixConv2d module."""
        return self.act(self.bn(torch.cat([m(x) for m in self.m], 1)))


class Ensemble(nn.ModuleList):
    """Ensemble of models."""

    def __init__(self):
        """Initialize Ensemble model."""
        super().__init__()

    def forward(self, x, augment=False, profile=False):
        """Forward pass through Ensemble model."""
        y = [module(x, augment, profile)[0] for module in self]
        y = torch.cat(y, 1)
        return y, None


def attempt_load(weights, device=None, inplace=True, fuse=True):
    """Load/attempt to download model weights from local file or url."""
    from models.yolo import Detect, Model

    if device is None:
        device = select_device("cpu")

    model = Ensemble()
    for w in weights if isinstance(weights, list) else [weights]:
        ckpt = torch.load(w, map_location=device)
        ckpt = (ckpt.get("ema") or ckpt["model"]).to(device).float()

        if not hasattr(ckpt, "stride"):
            ckpt.stride = torch.tensor([32.0])
        if hasattr(ckpt, "names") and isinstance(ckpt.names, (list, tuple)):
            ckpt.names = dict(enumerate(ckpt.names))

        model.append(ckpt.fuse().eval() if fuse and hasattr(ckpt, "fuse") else ckpt.eval())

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
            m.inplace = inplace
        elif t is nn.Upsample and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None

    if len(model) == 1:
        return model[-1]

    for k in "names", "stride":
        setattr(model, k, getattr(model[-1], k))
    model._modules = model._modules[str(len(model) - 1)]
    return model


def select_device(device="", batch_size=0, newline=True):
    """Select device for training/inference."""
    s = f"YOLOv5 🚀 torch-{torch.__version__} "
    device = str(device).strip().lower().replace("cuda:", "")
    cpu = device == "cpu"
    if cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    elif device:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
        assert torch.cuda.is_available() and torch.cuda.device_count() >= len(
            device.split(",")
        ), f"Invalid CUDA 'device={device}' requested, use 'device=cpu' or valid CUDA devices."

    cuda = not cpu and torch.cuda.is_available()
    if cuda:
        n = torch.cuda.device_count()
        if n > 1 and batch_size > 0:
            assert batch_size % n == 0, f"batch-size {batch_size} not multiple of GPU count {n}."
        space = " " * (len(s) + 1)
        for i, d in enumerate(device.split(",") if device else range(n)):
            p = torch.cuda.get_device_properties(i)
            s += f"{'' if i == 0 else space}CUDA:{d} ({p.name}, {p.total_memory / 1024 ** 3:.0f}GB)\n"
    else:
        s += "CPU\n"

    if not newline:
        s = s.rstrip()
    return torch.device("cuda:0" if cuda else "cpu")


import os
