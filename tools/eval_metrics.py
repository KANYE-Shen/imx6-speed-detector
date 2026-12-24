"""Evaluate a complete labeled split. Confusion rows are GT, columns predictions."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time
import unicodedata

import cv2
import numpy as np
import torch

# Direct execution from tools/ must resolve the sibling train/ package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from train.dataset import DetectionDataset, preprocess
from train.loss import paired_iou
from train.model import DEFAULT_LABELS, load_checkpoint, read_class_names
from train.train import DEVICES, select_device


def synchronize(device):
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()


def class_metrics(matrix, names):
    rows = []
    for index, name in enumerate(names):
        tp = int(matrix[index, index])
        support = int(matrix[index].sum())
        predicted = int(matrix[:, index].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * tp / (predicted + support) if predicted + support else 0.0
        rows.append(dict(class_id=index, name=name, precision=precision, recall=recall,
                         f1=f1, support=support))
    return rows


def draw_box(image, coords, color, thickness):
    height, width = image.shape[:2]
    cx, cy, w, h = coords
    left = max(0, min(width-1, round((cx-w/2)*width)))
    top = max(0, min(height-1, round((cy-h/2)*height)))
    right = max(left, min(width-1, round((cx+w/2)*width)-1))
    bottom = max(top, min(height-1, round((cy+h/2)*height)-1))
    cv2.rectangle(image, (left, top), (right, bottom), color, thickness, cv2.LINE_AA)


def bad_case_image(frame, gt, pred, target, estimate, iou, names):
    # OpenCV Hershey fonts lack Chinese glyphs. Keep IDs and use ASCII captions.
    aliases = {"背景": "background", "魔方": "puzzle cube", "小车": "toy car", "水杯": "cup"}

    def caption(index):
        name = names[index]
        return f"{index} " + aliases.get(name, name if name.isascii() else "")

    green, red = (60, 235, 75), (50, 60, 255)
    view = frame.copy()
    if gt > 0:
        draw_box(view, target, green, 4)
    if pred > 0 or gt > 0:
        draw_box(view, estimate, red, 2)
    iou_text = "N/A" if iou is None else f"{iou:.3f}"
    note = " (raw box)" if pred == 0 and gt > 0 else ""
    lines = [(f"GT: {caption(gt)}", green), (f"Pred: {caption(pred)}{note}   IoU: {iou_text}", red)]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(1.0, max(0.55, view.shape[1]/1100))
    width = max([view.shape[1]] + [cv2.getTextSize(s, font, scale, 2)[0][0] + 28 for s, _ in lines])
    line_height = round(42 * scale) + 8
    view = cv2.copyMakeBorder(view, 2*line_height, 0, 0, width-view.shape[1],
                              cv2.BORDER_CONSTANT, value=(24, 24, 24))
    for i, (text, color) in enumerate(lines, 1):
        cv2.putText(view, text, (12, i*line_height-9), font, scale, color, 2, cv2.LINE_AA)
    return view


def write_image(path, image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise RuntimeError(f"无法编码错例 {path}")
    path.write_bytes(data.tobytes())


@torch.inference_mode()
def evaluate(model, dataset, names, device, out_dir):
    bad_dir = out_dir / "bad_cases"
    bad_dir.mkdir(parents=True, exist_ok=True)
    model.to(device).eval()
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    elapsed = 0.0
    ious, correct_fg, errors = [], [], []
    # Warm up outside the timer. Measure batch-one forward only, including device sync.
    warmup = torch.zeros(1, 3, dataset.img_size, dataset.img_size, device=device)
    for _ in range(3):
        model(warmup)
    synchronize(device)
    for index, path in enumerate(dataset.images):
        frame, gt, target = dataset.sample(index)
        inputs = preprocess(frame, dataset.img_size).unsqueeze(0).to(device)
        synchronize(device)
        start = time.perf_counter()
        logits, boxes = model(inputs)
        synchronize(device)
        elapsed += time.perf_counter() - start
        if not (torch.isfinite(logits).all() and torch.isfinite(boxes).all()):
            raise FloatingPointError(f"{path}: 模型产生非有限数")
        pred = int(logits.argmax(1).item())
        estimate = boxes[0].cpu()
        matrix[gt, pred] += 1
        iou = None
        if gt > 0:
            iou = paired_iou(estimate.unsqueeze(0), torch.from_numpy(target).unsqueeze(0)).item()
            ious.append(iou)
            correct_fg.append(pred == gt)
        if pred != gt or (iou is not None and iou < 0.5):
            image = bad_case_image(frame, gt, pred, target, estimate.tolist(), iou, names)
            output = bad_dir / f"{index:06d}_{path.stem}.jpg"
            write_image(output, image)
            errors.append(dict(source=str(path), image=str(output.relative_to(out_dir)),
                               gt=gt, pred=pred, iou=iou))
    # Localization recalls use all GT positives regardless of class. Also report
    # joint recalls so a positive guessed as background cannot count as detected.
    def recall(threshold, require_class=False):
        if not ious:
            return None
        return sum(value >= threshold and (ok or not require_class)
                   for value, ok in zip(ious, correct_fg)) / len(ious)

    total = len(dataset)
    return {
        "samples": total, "class_names": names, "foreground": len(ious),
        "overall_accuracy": int(matrix.trace()) / total,
        "per_class": class_metrics(matrix, names), "confusion_matrix": matrix.tolist(),
        "mIoU": sum(ious)/len(ious) if ious else None,
        "IoU@0.5": recall(0.5), "IoU@0.75": recall(0.75),
        "class_correct_IoU@0.5": recall(0.5, True), "class_correct_IoU@0.75": recall(0.75, True),
        "device": str(device), "mean_inference_ms": elapsed * 1000 / total,
        "bad_case_count": len(errors), "bad_cases": errors,
    }


def format_report(metrics):
    def pad(text, width):
        size = sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in text)
        return text + " " * max(1, width-size)

    def ratio(value):
        return "N/A" if value is None else f"{value:.2%}"

    names = metrics["class_names"]
    width = max(14, max(map(len, names)) * 2 + 5)
    lines = [f"Overall Accuracy: {metrics['overall_accuracy']:.2%}   N={metrics['samples']}",
             pad("Class", width) + " Precision    Recall        F1   Support"]
    for row in metrics["per_class"]:
        label = f"{row['class_id']} {row['name']}"
        lines.append(pad(label, width) + f"{row['precision']:10.4f}{row['recall']:10.4f}"
                     f"{row['f1']:10.4f}{row['support']:10d}")
    lines += ["", "Confusion Matrix (row = GT, column = Pred)",
              pad("GT / Pred", width) + "".join(f"{i:8}" for i in range(len(names)))]
    for i, counts in enumerate(metrics["confusion_matrix"]):
        lines.append(pad(f"{i} {names[i]}", width) + "".join(f"{n:8d}" for n in counts))
    lines += ["", f"Foreground: {metrics['foreground']}   mIoU: {ratio(metrics['mIoU'])}",
              f"Box recall      IoU@0.5: {ratio(metrics['IoU@0.5'])}   IoU@0.75: {ratio(metrics['IoU@0.75'])}",
              f"Class + box     IoU@0.5: {ratio(metrics['class_correct_IoU@0.5'])}   "
              f"IoU@0.75: {ratio(metrics['class_correct_IoU@0.75'])}",
              f"Mean inference ({metrics['device']}): {metrics['mean_inference_ms']:.3f} ms/frame",
              f"Bad cases: {metrics['bad_case_count']}"]
    return "\n".join(lines)


def save_results(metrics, out_dir):
    names, matrix = metrics["class_names"], metrics["confusion_matrix"]
    for filename, obj in (("metrics.json", metrics),
                          ("confusion_matrix.json", {"rows_gt": names, "columns_pred": names, "matrix": matrix})):
        (out_dir / filename).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
                                        + "\n", encoding="utf-8")
    with (out_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["GT / Pred", *names])
        for name, counts in zip(names, matrix):
            writer.writerow([name, *counts])
    report = format_report(metrics)
    (out_dir / "report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="直接包含 images/ 和 labels/ 的目录")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out-dir", type=Path, default=Path("eval_results"))
    parser.add_argument("--device", choices=DEVICES, default="auto")
    args = parser.parse_args()
    names = read_class_names(args.labels)
    model, state = load_checkpoint(args.ckpt, names)
    data = DetectionDataset(args.data_dir, split=None, img_size=state["img_size"], num_classes=len(names))
    device = select_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    results = evaluate(model, data, names, device, args.out_dir)
    save_results(results, args.out_dir)


if __name__ == "__main__":
    main()
