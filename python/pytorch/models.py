"""PyTorch model zoo used for the .pt2 direct import experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from common.seeding import SEED, rng


@dataclass
class ModelSpec:
    name: str
    factory: Callable[[], nn.Module]
    input_shapes: list[tuple[int, ...]]  # batch dimension first
    input_names: list[str]
    output_names: list[str]
    task: str
    pretrained: str = ""  # torchvision weights enum name, "" = random init (seed 42)
    dynamic_seq_axis: int | None = None  # axis to try as dynamic sequence length
    notes: str = ""
    tags: list[str] = field(default_factory=list)

    def build(self) -> nn.Module:
        torch.manual_seed(SEED)
        return self.factory().eval()

    def example_inputs(self, batch: int = 1, seq: int | None = None) -> tuple[torch.Tensor, ...]:
        out = []
        for name, shape in zip(self.input_names, self.input_shapes, strict=True):
            s = list(shape)
            s[0] = batch
            if seq is not None and self.dynamic_seq_axis is not None:
                s[self.dynamic_seq_axis] = seq
            g = rng(SEED, f"{self.name}/{name}/{tuple(s)}")
            out.append(torch.from_numpy(g.standard_normal(s).astype(np.float32)))
        return tuple(out)


class LinearReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 8)

    def forward(self, x):
        return torch.relu(self.fc(x))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
        )  # fmt: skip
        self.avgpool = nn.AdaptiveAvgPool2d(1)  # same layout as torchvision (features -> avgpool -> flatten -> fc)
        self.fc = nn.Linear(64, 10)
        # make BatchNorm statistics non-trivial so the folded graph is actually tested
        g = torch.Generator().manual_seed(SEED)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.1)
                m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)

    def forward(self, x):
        return self.fc(torch.flatten(self.avgpool(self.features(x)), 1))


class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=16, hidden_size=32, num_layers=2, batch_first=True)
        self.head = nn.Linear(32, 4)

    def forward(self, x):
        y, _ = self.lstm(x)
        return self.head(y[:, -1])


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.0, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        return self.head(self.encoder(x).mean(dim=1))


def _tv(name: str, weights: str):
    def f():
        import torchvision

        return getattr(torchvision.models, name)(weights=weights)

    return f


ZOO: dict[str, ModelSpec] = {
    s.name: s
    for s in [
        ModelSpec("linear_relu", LinearReLU, [(1, 16)], ["x"], ["y"], "regression"),
        ModelSpec("mlp", MLP, [(1, 64)], ["x"], ["logits"], "classification"),
        ModelSpec("cnn", SmallCNN, [(1, 3, 32, 32)], ["image"], ["logits"], "classification"),
        ModelSpec(
            "lstm", LSTMModel, [(1, 20, 16)], ["seq"], ["y"], "regression", dynamic_seq_axis=1,
            notes="2-layer LSTM. nn.LSTM is not a Core ATen op and is decomposed into cell ops.",
        ),
        ModelSpec(
            "transformer", TinyTransformer, [(1, 16, 64)], ["tokens"], ["logits"], "classification",
            dynamic_seq_axis=1, notes="2-layer nn.TransformerEncoder (d_model=64, 4 heads, GELU).",
        ),
        ModelSpec(
            "resnet18", _tv("resnet18", "IMAGENET1K_V1"), [(1, 3, 224, 224)], ["image"], ["logits"],
            "classification", pretrained="ResNet18_Weights.IMAGENET1K_V1", tags=["pretrained"],
        ),
        ModelSpec(
            "mobilenet_v3_small", _tv("mobilenet_v3_small", "IMAGENET1K_V1"), [(1, 3, 224, 224)], ["image"],
            ["logits"], "classification", pretrained="MobileNet_V3_Small_Weights.IMAGENET1K_V1",
            tags=["pretrained"],
        ),
    ]
}  # fmt: skip
