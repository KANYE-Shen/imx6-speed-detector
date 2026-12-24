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
    """MobileNetV2 inverted residual with torchvision-compatible weight names."""

    def __init__(self, cin, cout, stride, expand):
        super().__init__()
        hidden = cin * expand
        self.use_res_connect = stride == 1 and cin == cout
        layers = []
        if expand != 1:
            layers.append(conv_bn_relu(cin, hidden, 1))
        layers.extend((
            conv_bn_relu(hidden, hidden, 3, stride, 1, groups=hidden),
            nn.Conv2d(hidden, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        ))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2DualHead(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must include background and foreground")
        layers = [conv_bn_relu(3, 32, 3, 2, 1)]
        cin = 32
        # (expansion, channels, blocks, first stride). 0..10 match torchvision.
        for expand, cout, count, stride in (
            (1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2),
            (3, 128, 2, 2),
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


def load_imagenet_backbone(model):
    """Load only the shared stem and blocks, including BN running statistics."""
    try:
        import torchvision.models as tvm

        source = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1)
        weights = source.features[:11].state_dict()
        backbone = model.backbone[:11]
        target = backbone.state_dict()
        # Check the entire mapping before load_state_dict can copy any tensors.
        if weights.keys() != target.keys() or any(weights[k].shape != target[k].shape for k in target):
            raise ValueError("MobileNetV2 前 11 个模块的参数名或形状不匹配")
        backbone.load_state_dict(weights, strict=True)
    except Exception as error:
        reason = " ".join(str(error).splitlines()) or type(error).__name__
        print(f"[WARN] 未能加载 ImageNet 预训练骨干，回退为随机初始化: {reason}")
        return False
    print("[INFO] 已加载 ImageNet MobileNetV2 预训练骨干 (11/11 blocks)")
    return True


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
