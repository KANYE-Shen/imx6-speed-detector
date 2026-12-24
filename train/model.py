"""Fixed-resolution, single-object network for the ncnn deployment graph."""

from pathlib import Path

import torch
from torch import nn

IMAGE_SIZE = 192
DEFAULT_LABELS = Path(__file__).resolve().parents[1] / "models" / "labels_zh.txt"


def read_class_names(path=DEFAULT_LABELS):
    names = Path(path).read_text(encoding="utf-8-sig").splitlines()
    names = [name.strip() for name in names]
    if len(names) < 2 or names[0] != "背景" or not all(names) or len(set(names)) != len(names):
        raise ValueError(f"{path}: 类别必须唯一、非空，第 0 行必须是背景，至少有一个前景类")
    return names


def load_checkpoint(path, names=None):
    # Training saves only tensors and plain Python metadata.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["img_size"] != IMAGE_SIZE:
        raise ValueError("权重与固定 192×192 输入不匹配")
    if names is not None and (len(names) != checkpoint["num_classes"] or
                              list(names) != list(checkpoint.get("class_names", names))):
        raise ValueError("权重与标签文件的类别数量或顺序不一致")
    model = MobileNetV2DualHead(checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval(), checkpoint


def conv_bn_relu(cin, cout, kernel, stride=1, padding=0, groups=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, padding, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=False),
    )


class InvertedBottleneck(nn.Module):
    """MobileNetV2 expansion, depthwise filtering and linear projection.

    Skip additions are deliberately omitted to keep Add out of the target graph.
    """

    def __init__(self, cin, cout, stride, expand):
        super().__init__()
        hidden = cin * expand
        self.layers = nn.Sequential(
            conv_bn_relu(cin, hidden, 1),
            conv_bn_relu(hidden, hidden, 3, stride, 1, groups=hidden),
            nn.Conv2d(hidden, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        return self.layers(x)


class MobileNetV2DualHead(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must include background and foreground")
        layers = [conv_bn_relu(3, 16, 3, 2, 1)]
        cin = 16
        # (channels, first stride, expansion, blocks). Final expansion fits 600k.
        for cout, stride, expand, count in (
            (24, 2, 2, 2), (32, 2, 3, 2), (64, 2, 4, 3),
            (96, 1, 4, 2), (128, 2, 3, 2),
        ):
            for block in range(count):
                layers.append(InvertedBottleneck(cin, cout, stride if block == 0 else 1, expand))
                cin = cout
        layers.append(conv_bn_relu(128, 128, 1))
        self.backbone = nn.Sequential(*layers)
        self.cls_spatial = conv_bn_relu(128, 128, 6, groups=128)
        self.cls_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(inplace=False), nn.Linear(64, num_classes)
        )
        # Keep all 36 spatial cells for localization.
        self.reg_spatial = conv_bn_relu(128, 32, 1)
        self.reg_head = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128), nn.ReLU(inplace=False), nn.Linear(128, 4), nn.Sigmoid()
        )

    def forward(self, x):
        features = self.backbone(x)
        cls_logits = self.cls_head(torch.flatten(self.cls_spatial(features), 1))
        bbox_pred = self.reg_head(torch.flatten(self.reg_spatial(features), 1))
        return cls_logits, bbox_pred


if __name__ == "__main__":
    net = MobileNetV2DualHead(num_classes=4).eval()
    inputs = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        logits, boxes = net(inputs)
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print("input:", tuple(inputs.shape))
    print("cls_logits:", tuple(logits.shape), "bbox_pred:", tuple(boxes.shape))
    print(f"Total params: {total:,}\nTrainable params: {trainable:,}")
    print(f"FP32 weights: {4 * total / 1024**2:.3f} MiB")
    assert logits.shape == (2, 4) and boxes.shape == (2, 4)
    assert ((boxes >= 0) & (boxes <= 1)).all()
    assert 300_000 <= total <= 600_000
