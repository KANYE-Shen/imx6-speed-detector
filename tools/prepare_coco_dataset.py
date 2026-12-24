"""Build single-object train/val/test splits from COCO 2017. Run from the repo root.

Only the annotation archive and selected JPEGs are downloaded. Reruns reuse the
cache. Evaluation uses distinct source images. If a training class is scarce,
additional, distinct clean crops may come from its training images only.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import http.client
from itertools import islice
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile

import cv2
import numpy as np


DEFAULT_MAP = "水杯=cup,水瓶=bottle,手机=cell phone,鼠标=mouse"
HARD = {"dining table", "keyboard", "laptop", "book", "tv", "chair", "person"}
CONFUSERS = {"wine glass", "vase", "remote"}
HOSTS = ("https://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org")
SPLITS = ("val", "test", "train")  # Reserve both evaluation sets before training.
NETWORK_ERRORS = (OSError, http.client.HTTPException)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="数据集输出目录")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/.cache"), help="标注及原始图缓存")
    parser.add_argument("--labels", type=Path, default=Path("models/labels_zh.txt"), help="中文类别文件")
    parser.add_argument("--class-map", default=DEFAULT_MAP, help="按类别编号排列的 中文名=COCO名 列表")
    parser.add_argument("--write-labels", action="store_true", help="允许用新映射覆盖已有标签")
    for split, n in (("train", 700), ("val", 120), ("test", 100)):
        parser.add_argument(f"--per-class-{split}", type=int, default=n, help=f"{split} 每类样本数")
    parser.add_argument("--workers", type=int, default=24, help="并发下载线程数")
    parser.add_argument("--max-side", type=int, default=480, help="输出图像最长边上限")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()
    counts = {s: getattr(args, f"per_class_{s}") for s in SPLITS}
    if min(counts.values()) < 0 or not any(counts.values()) or min(args.workers, args.max_side) < 1:
        parser.error("样本数必须非负且不能全为零，workers 和 max-side 必须为正数")
    names, categories = ["背景"], []
    for item in args.class_map.split(","):
        parts = [s.strip() for s in item.split("=")]
        if (len(parts) != 2 or not all(parts) or parts[0] in names or parts[1] in categories
                or "\n" in item or "\r" in item):
            parser.error("--class-map 需要唯一、非空的 中文名=COCO名 对")
        names.append(parts[0])
        categories.append(parts[1])
    if args.labels.exists() and not args.write_labels:
        actual = args.labels.read_text(encoding="utf-8-sig").splitlines()
        if [line.strip() for line in actual] != names:
            parser.error(f"{args.labels} 与类别映射不符，请指定其他 --labels 或使用 --write-labels")
    return args, counts, names, categories


def download_archive(path):
    """Keep interrupted transfers and resume only when the server honors Range."""
    part = path.with_suffix(".zip.part")
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        url = f"{HOSTS[attempt % len(HOSTS)]}/annotations/{path.name}"
        req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        print(f"下载 {path.name}，已缓存 {offset:,} 字节", flush=True)
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                append = response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("服务器返回了错误的续传范围")
                with part.open("ab" if append else "wb") as out:
                    shutil.copyfileobj(response, out, 1024 * 1024)
            if not zipfile.is_zipfile(part):
                raise ValueError("下载的 ZIP 不完整")
            part.replace(path)
            return
        except NETWORK_ERRORS + (ValueError,) as error:
            if getattr(error, "code", None) == 416:
                part.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def annotation_paths(cache):
    cache.mkdir(parents=True, exist_ok=True)
    paths = {s: cache / f"instances_{s}.json" for s in ("val2017", "train2017")}
    missing = [p for p in paths.values() if not p.is_file()]
    if missing:
        archive = cache / "annotations_trainval2017.zip"
        if not archive.exists():
            download_archive(archive)
        with zipfile.ZipFile(archive) as z:
            for path in missing:
                part = path.with_suffix(".json.part")
                with z.open(f"annotations/{path.name}") as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                part.replace(path)
    return paths


def coco_records(path):
    """Decode one top-level array element at a time, discarding large segmentations."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as stream:
        buf, pos = "", 0

        def refill():
            nonlocal buf, pos
            chunk = stream.read(1024 * 1024)
            if not chunk:
                raise ValueError(f"{path} 的 JSON 不完整或格式有误")
            buf, pos = buf[pos:] + chunk, 0

        def peek():
            nonlocal pos
            while True:
                if pos == len(buf):
                    refill()
                if not buf[pos].isspace():
                    return buf[pos]
                pos += 1

        def value():
            nonlocal pos
            peek()
            while True:
                try:
                    obj, pos = decoder.raw_decode(buf, pos)
                    return obj
                except json.JSONDecodeError:
                    refill()

        if peek() != "{":
            raise ValueError(f"{path} 不是 COCO JSON")
        pos += 1
        while peek() != "}":
            key = value()
            if peek() != ":":
                raise ValueError(f"{path}: 缺少冒号")
            pos += 1
            if peek() == "[":
                pos += 1
                while peek() != "]":
                    yield key, value()
                    if peek() == ",":
                        pos += 1
                pos += 1
            else:
                value()  # info
            if peek() == ",":
                pos += 1


@dataclass
class Image:
    source: str
    image_id: int
    filename: str
    width: int
    height: int
    targets: list


@dataclass
class Sample:
    image: Image
    label: int
    box: tuple  # source pixel edges, or () for background
    window: tuple


def crop_origin(lo, hi, side, limit, rng):
    # Sample directly from the feasible integer positions, without clipping the box.
    center = (lo + hi) / 2
    left = math.ceil(max(0, hi - side, center - 0.82 * side))
    right = math.floor(min(limit - side, lo, center - 0.18 * side))
    return rng.randint(left, right) if left <= right else None


def isolate(image, box, rng):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    size = max(w, h)
    if size < 32:
        return None
    low, high = math.ceil(1.7 * size), math.floor(4.2 * size)
    if low > min(image.width, image.height):
        return None
    for _ in range(48):
        # Bound both integer sides, including after aspect-ratio rounding.
        ratio = rng.uniform(0.8, 1.35)
        lo = math.ceil(max(low, low / ratio))
        hi = math.floor(min(high, high / ratio, image.height, image.width / ratio))
        if lo > hi:
            continue
        height = rng.randint(lo, hi)
        width = round(height * ratio)
        if not (0.8 <= width / height <= 1.35 and 0.04 <= w*h/(width*height) <= 0.68):
            continue
        x = crop_origin(x1, x2, width, image.width, rng)
        y = crop_origin(y1, y2, height, image.height, rng)
        if x is None or y is None:
            continue
        # All target annotations block a crop, even tiny boxes and crowds.
        for _, other, _ in image.targets:
            if other is box:
                continue
            a, b, c, d = other
            if a < x + width and c > x and b < y + height and d > y:
                break
        else:
            return (x, y, x + width, y + height)
    return None


def foreground(image, rng):
    full = (0, 0, image.width, image.height)
    for label, box, crowd in image.targets:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if crowd or min(w, h) < 24:
            continue
        if len(image.targets) == 1 and 0.035 <= w*h/(image.width*image.height) <= 0.72:
            yield Sample(image, label, box, full)
        else:
            window = isolate(image, box, rng)
            if window:
                yield Sample(image, label, box, window)


def candidates(path, source, categories, mapping, rng):
    print(f"筛选 {source} ...", flush=True)
    # The COCO JSON keys can occur in any order. Index only relevant annotations.
    images = {}
    targets = defaultdict(list)
    hard, excluded = set(), set()
    hard_ids = {categories[name] for name in HARD if name in categories}
    avoid_ids = {categories[name] for name in CONFUSERS if name in categories}
    for key, obj in coco_records(path):
        if key == "images":
            images[obj["id"]] = (obj["file_name"], obj["width"], obj["height"])
        elif key == "annotations":
            i, cat = obj["image_id"], obj["category_id"]
            if cat in mapping:
                targets[i].append((mapping[cat], obj["bbox"], obj.get("iscrowd", 0)))
            elif cat in avoid_ids:
                excluded.add(i)
            elif cat in hard_ids:
                hard.add(i)
        elif key == "categories" and obj["name"] in categories and categories[obj["name"]] != obj["id"]:
            raise ValueError(f"COCO 类别编号不一致: {obj['name']}")
    pools = defaultdict(list)
    for i in sorted(images):
        name, width, height = images[i]
        if min(width, height) <= 0 or Path(name).name != name:
            raise ValueError(f"图像元数据无效: {i}")
        image = Image(source, i, name, width, height, [])
        if i in targets:
            for label, (x, y, w, h), crowd in targets[i]:
                box = (max(0, x), max(0, y), min(x+w, width), min(y+h, height))
                if box[2] > box[0] and box[3] > box[1]:
                    image.targets.append((label, box, crowd))
            for sample in foreground(image, rng):
                pools[sample.label].append(sample)
        elif i not in excluded:
            # Keep hard (-1) and general (0) backgrounds disjoint.
            pools[-1 if i in hard else 0].append(Sample(image, 0, (), (0, 0, width, height)))
    # Full frames are preferred per image, not globally sorted into evaluation.
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def decode(data, image):
    if not data:
        return None
    try:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error:
        return None
    if frame is not None and frame.shape[:2] == (image.height, image.width):
        return frame
    return None


def read_frame(image, raw):
    path = raw / image.filename
    for cached in (path, raw / image.source / image.filename):
        if cached.is_file():
            frame = decode(cached.read_bytes(), image)
            if frame is not None:
                return frame
    for attempt in range(4):
        url = f"{HOSTS[attempt % len(HOSTS)]}/{image.source}/{image.filename}"
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                data = response.read()
            frame = decode(data, image)
            if frame is None:
                raise ValueError("图片解码失败或尺寸与标注不匹配")
        except NETWORK_ERRORS + (ValueError,) as error:
            if attempt == 3:
                print(f"跳过 {url}: {error}", file=sys.stderr)
                return None
            time.sleep(2 ** attempt)
            continue
        part = path.with_suffix(".jpg.part")
        part.write_bytes(data)
        part.replace(path)
        return frame


def render(sample, raw, max_side):
    frame = read_frame(sample.image, raw)
    if frame is None:
        return None
    x, y, right, bottom = sample.window
    frame = frame[y:bottom, x:right]
    h, w = frame.shape[:2]
    scale = min(1.0, max_side / max(w, h))
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    if scale < 1:
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"JPEG 编码失败: {sample.image.filename}")
    return jpeg.tobytes(), width, height


def save_sample(directory, number, sample, rendered, names):
    jpeg, width, height = rendered
    stem = f"{number:06d}"
    norm, pixels = [0.0] * 4, [0.0] * 4
    if sample.label:
        x, y, right, bottom = sample.window
        w, h = right - x, bottom - y
        a, b, c, d = sample.box
        norm = [((a+c)/2-x)/w, ((b+d)/2-y)/h, (c-a)/w, (d-b)/h]
        pixels = [(a-x)/w*width, (b-y)/h*height, (c-x)/w*width, (d-y)/h*height]
    obj = {
        "image": stem + ".jpg", "width": width, "height": height,
        "class_id": sample.label, "class_name": names[sample.label],
        "bbox_xywh_norm": norm, "bbox_xyxy_px": pixels,
        "image_id": sample.image.image_id, "coco_split": sample.image.source,
        "crop_xyxy_px": sample.window,
    }
    label = directory / "labels" / stem
    label.with_suffix(".json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    label.with_suffix(".txt").write_text(
        f"{sample.label} " + " ".join(f"{v:.9f}" for v in norm) + "\n", encoding="ascii")
    (directory / "images" / obj["image"]).write_bytes(jpeg)


def extra_views(originals, rng):
    """Round-robin over training sources. Never pad with identical windows."""
    windows = {(s.image.image_id, s.window) for s in originals}
    active = list(originals)
    while active:
        rng.shuffle(active)
        next_round = []
        for sample in active:
            window = isolate(sample.image, sample.box, rng)
            key = (sample.image.image_id, window)
            if window and key not in windows:
                windows.add(key)
                next_round.append(sample)
                yield Sample(sample.image, sample.label, sample.box, window)
        active = next_round


def build(args, stage, counts, names, pools, rng, executor):
    raw = args.cache_dir / "raw_images"
    raw.mkdir(exist_ok=True)
    used = set()
    stats, sources = {}, {}
    # Prefer scarce classes when a scene offers clean crops for several labels.
    order = sorted(range(1, len(names)), key=lambda k: sum(len(p[k]) for p in pools.values()))

    def prepare(sample):
        return render(sample, raw, args.max_side)

    for split in SPLITS:
        directory = stage / split
        for kind in ("images", "labels"):
            (directory / kind).mkdir(parents=True)
        stats[split], sources[split] = Counter(), set()
        quota = counts[split]
        if not quota:
            continue
        available = ["train2017"] if split == "train" else ["val2017", "train2017"]

        def unique(key):
            for source in available:
                for sample in pools[source][key]:
                    if sample.image.image_id not in used:
                        used.add(sample.image.image_id)
                        yield sample

        def take(stream, n):
            selected = []
            while len(selected) < n:
                # Only claim IDs actually needed. Consume results in selection order,
                # regardless of thread completion order or cache hits.
                batch = list(islice(stream, min(args.workers * 2, n - len(selected))))
                if not batch:
                    break
                for sample, rendered in zip(batch, executor.map(prepare, batch)):
                    if rendered is None:
                        continue
                    stats[split][sample.label] += 1
                    sources[split].add(sample.image.image_id)
                    save_sample(directory, sum(stats[split].values()), sample, rendered, names)
                    selected.append(sample)
            return selected

        for label in order:
            originals = take(unique(label), quota)
            if split == "train" and len(originals) < quota:
                take(extra_views(originals, rng), quota - len(originals))
            total = stats[split][label]
            print(f"{split} {names[label]}: {total}/{quota}，独立原图 {len(originals)}", flush=True)
            if total < quota:
                raise ValueError(f"{split} {names[label]} 合格样本不足，检查下载或降低每类配额")

        hard_n = round(quota * 0.7)
        hard = take(unique(-1), hard_n)
        general = take(unique(0), quota - len(hard))
        hard.extend(take(unique(-1), quota - len(hard) - len(general)))
        print(f"{split} 背景: {stats[split][0]}/{quota}，强负样本 {len(hard)}", flush=True)
        if stats[split][0] < quota:
            raise ValueError(f"{split} 背景样本不足，检查下载或降低每类配额")
    return stats, sources


def check_output(root):
    # A rerun can replace its own output, never unrelated camera captures.
    for split in SPLITS:
        images, labels = root / split / "images", root / split / "labels"
        if not images.exists() and not labels.exists():
            continue
        expected = set()
        for path in images.iterdir() if images.exists() else ():
            label = labels / (path.stem + ".json")
            if (path.suffix != ".jpg" or not path.stem.isdigit() or not label.is_file()
                    or "coco_split" not in json.loads(label.read_text(encoding="utf-8"))):
                raise ValueError(f"{path} 并非本脚本生成，请另选 --out-dir")
            expected.update((label, label.with_suffix(".txt")))
        if labels.exists() and set(labels.iterdir()) - expected:
            raise ValueError(f"{labels} 含其他标注，请另选 --out-dir")


def publish(stage, root):
    # Only swap complete directories. Smaller reruns must not leave stale samples.
    previous = stage / "previous"
    previous.mkdir()
    moves = []
    try:
        for split in SPLITS:
            (root / split).mkdir(exist_ok=True)
            for kind in ("images", "labels"):
                dest = root / split / kind
                if dest.exists():
                    old = previous / f"{split}-{kind}"
                    dest.rename(old)
                    moves.append((old, dest))
                src = stage / split / kind
                src.rename(dest)
                moves.append((dest, src))
    except BaseException:
        for src, dest in reversed(moves):
            src.rename(dest)
        raise


def main():
    args, counts, names, requested = arguments()
    check_output(args.out_dir)
    paths = annotation_paths(args.cache_dir)
    categories = {o["name"]: o["id"] for k, o in coco_records(paths["val2017"]) if k == "categories"}
    missing = set(requested) - categories.keys()
    if missing:
        raise ValueError(f"COCO 中没有这些类别: {sorted(missing)}")
    mapping = {categories[name]: i for i, name in enumerate(requested, 1)}
    rng = random.Random(args.seed)
    pools = {s: candidates(path, s, categories, mapping, rng) for s, path in paths.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir, prefix=".coco-") as tmp:
        stage = Path(tmp)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            stats, sources = build(args, stage, counts, names, pools, rng, executor)
        publish(stage, args.out_dir)
    if not args.labels.exists() or args.write_labels:
        args.labels.parent.mkdir(parents=True, exist_ok=True)
        args.labels.write_text("\n".join(names) + "\n", encoding="utf-8")
    print("\nsplit\t" + "\t".join(names) + "\t总计\t独立原图")
    for split in ("train", "val", "test"):
        row = [stats[split][i] for i in range(len(names))]
        print(split, *row, sum(row), len(sources[split]), sep="\t")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile, http.client.HTTPException) as exc:
        sys.exit(f"构建失败: {exc}")
