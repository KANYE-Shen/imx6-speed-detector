"""Train with real images or run an in-memory synthetic smoke test."""

import argparse
import csv
import os
import random
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

if __package__:
    from .dataset import DetectionDataset, preprocess
    from .loss import DualHeadDetectionLoss, paired_iou
    from .model import (DEFAULT_LABELS, IMAGE_SIZE, MobileNetV2DualHead, load_checkpoint,
                        load_imagenet_backbone, read_class_names)
else:
    from dataset import DetectionDataset, preprocess
    from loss import DualHeadDetectionLoss, paired_iou
    from model import (DEFAULT_LABELS, IMAGE_SIZE, MobileNetV2DualHead, load_checkpoint,
                       load_imagenet_backbone, read_class_names)

DEVICES = ("auto", "musa", "cuda", "mps", "cpu")


def select_device(requested="auto"):
    if requested in ("auto", "musa"):
        try:
            import torch_musa  # Registers the MUSA backend with PyTorch.
        except (ImportError, OSError, RuntimeError) as error:
            if requested == "musa" and not hasattr(torch, "musa"):
                raise RuntimeError("请使用与 PyTorch 匹配的 torch_musa 环境") from error
        if hasattr(torch, "musa") and torch.musa.is_available():
            return torch.device("musa")
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if requested in ("auto", "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested in ("cpu", "auto"):
        return torch.device("cpu")
    raise RuntimeError(f"请求的设备不可用: {requested}")


def synthetic_dataset(count, num_classes, seed):
    rng = np.random.default_rng(seed)
    images, labels, boxes = [], [], []
    for index in range(count):
        frame = rng.integers(0, 45, (192, 192, 3), dtype=np.uint8)
        label = index % num_classes
        box = [0.0] * 4
        if label:
            x, y = rng.integers(6, 106, size=2)
            w, h = rng.integers(30, 80, size=2)
            frame[y:y+h, x:x+w, (label-1) % 3] = 230
            box = [(x+w/2)/192, (y+h/2)/192, w/192, h/192]
        images.append(preprocess(frame))
        labels.append(label)
        boxes.append(box)
    return TensorDataset(torch.stack(images), torch.tensor(labels), torch.tensor(boxes, dtype=torch.float32))


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    seen = correct = foreground = 0
    cls_sum = l1_sum = giou_sum = iou_sum = 0.0
    with torch.set_grad_enabled(training):
        for images, labels, boxes in loader:
            images, labels, boxes = (t.to(device) for t in (images, labels, boxes))
            count = labels.size(0)
            if training:
                optimizer.zero_grad(set_to_none=True)
                # The 1x1 classification BN cannot estimate variance from one value.
                # Use its running statistics only on singleton batches.
                model.cls_spatial[1].train(count > 1)
            logits, pred = model(images)
            loss, parts = criterion(logits, pred, labels, boxes)
            if not torch.isfinite(loss):
                raise FloatingPointError("非有限损失，请检查数据与学习率")
            if training:
                loss.backward()
                optimizer.step()
            mask = labels > 0
            fg = int(mask.sum().item())
            seen += count
            foreground += fg
            correct += int((logits.detach().argmax(1) == labels).sum().item())
            cls_sum += parts["cls"].item() * count
            l1_sum += parts["smooth_l1"].item() * fg
            giou_sum += parts["giou"].item() * fg
            if fg:
                iou_sum += paired_iou(pred.detach()[mask], boxes[mask]).sum().item()
    # Match the foreground-only reduction even when batch composition varies.
    loss = (criterion.cls_weight * cls_sum / seen +
            (criterion.smooth_l1_weight * l1_sum + criterion.giou_weight * giou_sum) / max(1, foreground))
    return {"loss": loss, "acc": correct / seen, "iou": iou_sum / max(1, foreground)}


def save_checkpoint(path, state):
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--epochs", type=int, help="默认训练 50 轮，合成测试默认 2 轮")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, choices=[IMAGE_SIZE], default=IMAGE_SIZE)
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction,
                        help="加载 ImageNet 骨干，默认真实数据开启、合成测试关闭")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, help="加载进程数，macOS/合成测试默认 0，Windows 默认 2，Linux 默认 4")
    parser.add_argument("--resume", type=Path, help="从已有检查点权重继续微调训练")
    parser.add_argument("--export-dir", type=Path, help="训练后从 best.pt 导出 ONNX 和 ncnn")
    args = parser.parse_args()
    epochs = args.epochs if args.epochs is not None else (2 if args.synthetic_smoke else 50)
    if args.pretrained is None:
        args.pretrained = not args.synthetic_smoke
    if args.workers is None:
        if args.synthetic_smoke or sys.platform == "darwin":
            args.workers = 0
        else:
            args.workers = 2 if os.name == "nt" else 4
    if epochs < 1 or args.batch_size < 1 or not 0 < args.lr < float("inf"):
        parser.error("epochs、batch-size、lr 必须是正数")
    if args.workers < 0 or not 0 <= args.weight_decay < float("inf"):
        parser.error("workers 和 weight-decay 必须是非负有限数")
    names = read_class_names(args.labels)
    device = select_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.synthetic_smoke:
        train_set = synthetic_dataset(16, len(names), args.seed % 2**32)
        val_set = synthetic_dataset(8, len(names), (args.seed + 1) % 2**32)
    else:
        train_set, val_set = (DetectionDataset(args.data_dir, split, args.img_size, len(names), args.seed)
                              for split in ("train", "val"))
    print(f"device={device} train={len(train_set)} val={len(val_set)} workers={args.workers} classes={names}")
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers)
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    val_loader = DataLoader(val_set, shuffle=False, **loader_options)
    model = MobileNetV2DualHead(len(names))
    if args.resume is not None and args.resume.is_file():
        resumed, ckpt_meta = load_checkpoint(args.resume, names)
        model.load_state_dict(resumed.state_dict(), strict=True)
        print(f"[INFO] 已从检查点恢复权重: {args.resume} (epoch={ckpt_meta.get('epoch')}, score={ckpt_meta.get('best_score', 0):.4f})")
    elif args.pretrained:
        load_imagenet_backbone(model)
    model.to(device)
    criterion = DualHeadDetectionLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=args.lr * 0.02)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    with (args.save_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "train_acc", "train_iou", "val_loss", "val_acc",
                         "val_iou", "score", "lr", "seconds"])
        for epoch in range(1, epochs + 1):
            started = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            train = run_epoch(model, train_loader, criterion, device, optimizer)
            val = run_epoch(model, val_loader, criterion, device)
            scheduler.step()
            elapsed = perf_counter() - started
            score = (val["acc"] + val["iou"]) / 2
            improved = score > best_score
            best_score = max(score, best_score)
            writer.writerow([epoch, *train.values(), *val.values(), score, lr, elapsed])
            stream.flush()
            print(f"Epoch {epoch}/{epochs}", end=" ")
            for split, stats in (("train", train), ("val", val)):
                print(split, " ".join(f"{k}={v:.4f}" for k, v in stats.items()), end="  ")
            print(f"best_score={best_score:.4f} lr={lr:.6g} time={elapsed:.2f}s", flush=True)
            state = dict(model_state_dict=model.state_dict(), num_classes=len(names),
                         img_size=args.img_size, class_names=names, epoch=epoch, best_score=best_score)
            save_checkpoint(args.save_dir / "last.pt", state)
            if improved:
                save_checkpoint(args.save_dir / "best.pt", state)

    if args.export_dir is not None:
        if __package__:
            from .export_ncnn import export_model
        else:
            from export_ncnn import export_model

        best, checkpoint = load_checkpoint(args.save_dir / "best.pt", names)
        print(f"[INFO] 导出 best.pt (epoch={checkpoint['epoch']})")
        export_model(best, len(names), args.img_size, args.export_dir)


if __name__ == "__main__":
    main()
