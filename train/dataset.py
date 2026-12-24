"""Single-object data. Pass split=None to evaluate an entire images/labels pair."""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_image(path):
    # imdecode also handles Windows paths with Chinese characters.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码图像 {path}")
    return image


def preprocess(image, img_size=192):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    pixels = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))


def _manifest(path, images):
    by_name = {p.name: p for p in images}
    by_stem = {p.stem: p for p in images}
    selected = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        entry = line.strip().replace("\\", "/")
        if not entry or entry.startswith("#"):
            continue
        name = Path(entry).name
        image = by_name.get(name) or by_stem.get(name)
        if image is None:
            raise ValueError(f"{path}: 找不到图像 {entry}")
        selected.add(image)
    return selected


def list_images(root, split, seed=42):
    root = Path(root)
    if split not in (None, "train", "val", "test"):
        raise ValueError(f"无效 split: {split}")
    # A dedicated test/ may coexist with a flat training pool.
    separate = (split is not None and (root / split / "images").is_dir()) or (
        split in ("train", "val") and any((root / s / "images").is_dir() for s in ("train", "val"))
    )
    base = root / split if separate else root
    directory = base / "images"
    if not directory.is_dir() or not (base / "labels").is_dir():
        raise FileNotFoundError(f"{base} 需要 images/ 和 labels/ 两个目录")
    images = sorted(p for p in directory.iterdir() if p.is_file()
                    and p.suffix.lower() in IMAGE_EXTENSIONS)
    if len({p.stem for p in images}) != len(images):
        raise ValueError(f"{directory}: 不同图片不能共用同一标注文件名")
    if split is None or separate:
        return images

    lists = {}
    used = set()
    for name in ("train", "val", "test"):
        path = root / f"{name}.txt"
        if path.is_file():
            members = _manifest(path, images)
            if used & members:
                raise ValueError(f"{path}: 不同 split 中存在重复图像")
            lists[name] = members
            used.update(members)
    if split in lists:
        return sorted(lists[split])
    if split == "test":
        raise FileNotFoundError("扁平目录没有 test.txt，独立测试目录请使用 split=None")
    remaining = [p for p in images if p not in used]
    if "train" in lists or "val" in lists:
        return remaining
    random.Random(seed).shuffle(remaining)
    count = len(remaining)
    cut = max(1, min(count - 1, int(count * 0.85)))
    return remaining[:cut] if split == "train" else remaining[cut:]


def read_annotation(image_path, num_classes=4):
    base = image_path.parent.parent / "labels"
    json_path = base / (image_path.stem + ".json")
    txt_path = base / (image_path.stem + ".txt")
    path = json_path if json_path.is_file() else txt_path
    if not path.is_file():
        raise FileNotFoundError(f"{image_path}: 缺少标注，背景请提供空 TXT")
    text = path.read_text(encoding="utf-8-sig")
    try:
        if path == json_path:
            obj = json.loads(text)
            rows = [[obj["class_id"], *obj.get("bbox_xywh_norm", [])]]
        else:
            rows = [line.split() for line in text.splitlines() if line.strip()]
        # A single pair of heads can represent only one object. Prefer the largest.
        result = (0, np.zeros(4, dtype=np.float32))
        largest = 0.0
        for row in rows:
            label = int(row[0])
            if float(row[0]) != label or not 0 <= label < num_classes:
                raise ValueError(f"类别越界 {row[0]}")
            if label == 0 and len(row) == 1:
                continue
            if len(row) != 5:
                raise ValueError("需要 class_id cx cy w h")
            box = np.asarray(row[1:], dtype=np.float32)
            if not np.isfinite(box).all() or (box < 0).any() or (box > 1).any():
                raise ValueError("框坐标必须为 [0,1] 内有限数")
            if label == 0:
                continue
            cx, cy, w, h = box
            if w <= 0 or h <= 0 or min(cx-w/2, cy-h/2, 1-cx-w/2, 1-cy-h/2) < -1e-5:
                raise ValueError("前景框为空或超出图像边界")
            if w * h > largest:
                largest, result = w * h, (label, box)
        return result
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        raise ValueError(f"{path}: {error}") from error


def affine_box(box, scale, tx, ty, width, height):
    """Map edges in normalized coordinates. None rejects a nearly lost object."""
    center = (box[:2] - 0.5) * scale + 0.5 + np.array([tx, ty])
    half = box[2:] * (scale / 2.0)
    lo, hi = np.clip(center - half, 0, 1), np.clip(center + half, 0, 1)
    size = hi - lo
    if (size * [width, height] < 3).any() or size.prod() < 0.25 * box[2:].prod() * scale**2:
        return None
    return np.concatenate(((lo + hi) / 2, size)).astype(np.float32)


def augment(image, label, box, out_size=None):
    original, original_box = image, box
    box = box.copy()
    height, width = image.shape[:2]
    if random.random() < 0.5:
        image = cv2.flip(image, 1)
        if label > 0:
            box[0] = 1.0 - box[0]
    if random.random() < 0.7:
        scale = random.uniform(0.88, 1.12)
        tx, ty = random.uniform(-0.1, 0.1), random.uniform(-0.1, 0.1)
        if label > 0:
            box = affine_box(box, scale, tx, ty, width, height)
            if box is None:
                image, box = original, original_box.copy()
            else:
                matrix = np.array([[scale, 0, (1-scale)*(width-1)/2 + tx*width],
                                   [0, scale, (1-scale)*(height-1)/2 + ty*height]], dtype=np.float32)
                image = cv2.warpAffine(image, matrix, (width, height), borderValue=(114, 114, 114))
        else:
            matrix = np.array([[scale, 0, (1-scale)*(width-1)/2 + tx*width],
                               [0, scale, (1-scale)*(height-1)/2 + ty*height]], dtype=np.float32)
            image = cv2.warpAffine(image, matrix, (width, height), borderValue=(114, 114, 114))
    if out_size is not None and (image.shape[0] != out_size or image.shape[1] != out_size):
        image = cv2.resize(image, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    pixels = image.astype(np.float32)
    if random.random() < 0.8:
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)[:, :, None]
        pixels = gray + (pixels - gray) * random.uniform(0.85, 1.15)
        pixels = (pixels - 127.5) * random.uniform(0.85, 1.15) + 127.5 + random.uniform(-15, 15)
    if random.random() < 0.25:
        pixels += np.random.normal(0, random.uniform(1, 3.5), pixels.shape).astype(np.float32)
    return np.clip(pixels, 0, 255).astype(np.uint8), box


class DetectionDataset(Dataset):
    def __init__(self, root, split="train", img_size=192, num_classes=4, seed=42,
                 augment_train=True, cache_in_ram=True):
        self.images = list_images(root, split, seed)
        if not self.images:
            raise ValueError(f"{root}: {split or '完整数据集'} 没有图像")
        self.img_size = img_size
        self.training = split == "train" and augment_train
        self.targets = [read_annotation(path, num_classes) for path in self.images]
        self._cache = None
        if cache_in_ram and split in ("train", "val") and len(self.images) <= 6000:
            cache_side = int(img_size * 1.25) if self.training else img_size
            self._cache = [
                cv2.resize(read_image(p), (cache_side, cache_side), interpolation=cv2.INTER_LINEAR)
                for p in self.images
            ]

    def __len__(self):
        return len(self.images)

    def sample(self, index):
        """Also return the original BGR frame for overlay during evaluation."""
        image = self._cache[index].copy() if self._cache is not None else read_image(self.images[index])
        label, box = self.targets[index]
        if self.training:
            image, box = augment(image, label, box, out_size=self.img_size)
        return image, label, box.copy()

    def __getitem__(self, index):
        image, label, box = self.sample(index)
        return preprocess(image, self.img_size), torch.tensor(label, dtype=torch.long), torch.from_numpy(box)
