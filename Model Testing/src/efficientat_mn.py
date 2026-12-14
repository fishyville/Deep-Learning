"""EfficientAT MobileNetV3 ("mn") audio model, reduced to what the mn10_as checkpoint needs.

Adapted from https://github.com/fschmid56/EfficientAT (models/mn/*.py), MIT License, (c) 2022 Florian Schmid
(full licence in third_party/efficientat/LICENSE). Paper: F. Schmid, K. Koutini, G. Widmer, "Efficient
Large-Scale Audio Tagging via Transformer-to-CNN Knowledge Distillation", ICASSP 2023.

Changes: torchvision's ConvNormActivation replaced by an identical small Sequential (no torchvision needed);
only the channel squeeze-excitation and the 'mlp' head are kept; the STFT/mel front end is not part of the
model (we compute the log-mel ourselves in features.py). Module names are unchanged, so the pretrained
state dict loads strictly.
"""
from __future__ import annotations

from functools import partial

import torch
from torch import nn


def make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    return new_v + divisor if new_v < 0.9 * v else new_v


def conv_norm_act(cin, cout, kernel, stride=1, groups=1, dilation=1, norm=None, act=None) -> nn.Sequential:
    """Same layers (and names 0/1/2) as torchvision.ops.misc.ConvNormActivation."""
    layers = [nn.Conv2d(cin, cout, kernel, stride, (kernel - 1) // 2 * dilation, dilation=dilation,
                        groups=groups, bias=norm is None)]
    if norm is not None:
        layers.append(norm(cout))
    if act is not None:
        layers.append(act(inplace=True))
    return nn.Sequential(*layers)


class SqueezeExcitation(nn.Module):
    def __init__(self, dim: int, squeeze: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, squeeze), nn.Linear(squeeze, dim)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)                       # channel SE: pool over frequency and time
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(s.flatten(1)))))
        return x * s.view(s.shape[0], -1, 1, 1)


class ConcurrentSEBlock(nn.Module):
    """Kept as a wrapper (one channel-SE layer) so parameter names match the checkpoint."""

    def __init__(self, dim: int, se_r: int = 4):
        super().__init__()
        self.conc_se_layers = nn.ModuleList([SqueezeExcitation(dim, make_divisible(dim // se_r))])

    def forward(self, x):
        return self.conc_se_layers[0](x)


class InvertedResidual(nn.Module):
    def __init__(self, cin, kernel, cexp, cout, use_se, act, stride, norm):
        super().__init__()
        self.use_res_connect = stride == 1 and cin == cout
        act = nn.Hardswish if act == "HS" else nn.ReLU
        layers = []
        if cexp != cin:
            layers.append(conv_norm_act(cin, cexp, 1, norm=norm, act=act))                  # expand
        layers.append(conv_norm_act(cexp, cexp, kernel, stride, groups=cexp, norm=norm, act=act))  # depthwise
        if use_se:
            layers.append(ConcurrentSEBlock(cexp))
        layers.append(conv_norm_act(cexp, cout, 1, norm=norm))                                # project
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        y = self.block(x)
        return y + x if self.use_res_connect else y


# MobileNetV3-Large table: input ch, kernel, expanded ch, output ch, SE, activation, stride
_MN_CONF = [(16, 3, 16, 16, False, "RE", 1), (16, 3, 64, 24, False, "RE", 2), (24, 3, 72, 24, False, "RE", 1),
            (24, 5, 72, 40, True, "RE", 2), (40, 5, 120, 40, True, "RE", 1), (40, 5, 120, 40, True, "RE", 1),
            (40, 3, 240, 80, False, "HS", 2), (80, 3, 200, 80, False, "HS", 1), (80, 3, 184, 80, False, "HS", 1),
            (80, 3, 184, 80, False, "HS", 1), (80, 3, 480, 112, True, "HS", 1), (112, 3, 672, 112, True, "HS", 1),
            (112, 5, 672, 160, True, "HS", 2), (160, 5, 960, 160, True, "HS", 1), (160, 5, 960, 160, True, "HS", 1)]


class MN(nn.Module):
    """features: 17 layers (stem conv, 15 inverted-residual blocks, 1x1 conv to 960 ch);
    classifier: avg-pool -> flatten -> Linear(960, 1280) -> Hardswish -> Dropout -> Linear(1280, n)."""

    def __init__(self, width_mult: float = 1.0, num_classes: int = 527, dropout: float = 0.2):
        super().__init__()
        norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)
        ch = lambda c: make_divisible(c * width_mult)  # noqa: E731
        layers = [conv_norm_act(1, ch(16), 3, 2, norm=norm, act=nn.Hardswish)]
        for cin, k, cexp, cout, se, act, s in _MN_CONF:
            layers.append(InvertedResidual(ch(cin), k, ch(cexp), ch(cout), se, act, s, norm))
        last_in = ch(160)
        layers.append(conv_norm_act(last_in, 6 * last_in, 1, norm=norm, act=nn.Hardswish))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(6 * last_in, ch(1280)),
                                        nn.Hardswish(inplace=True), nn.Dropout(dropout, inplace=True),
                                        nn.Linear(ch(1280), num_classes))

    def forward(self, x):                               # x: (B, 1, 128 mel, frames)
        return self.classifier(self.features(x))
