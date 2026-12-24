"""Capture clean frames, annotate one object and save JSON plus YOLO labels.

Space/C freezes a frame. Left drag draws or resizes a corner, right drag moves.
0 saves a negative immediately. S/Enter saves, Esc resumes, Q quits.
T cycles train/val/test. M toggles motion proposals. R clears the box.
"""

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

DEFAULT_LABELS = Path(__file__).resolve().parents[1] / "models" / "labels_zh.txt"
SPLITS = ("train", "val", "test")
WINDOW = "Single-object annotation"


def motion_roi(previous, current):
    if previous is None or previous.shape != current.shape:
        return None
    diff = cv2.absdiff(previous, current)
    mask = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    region = max(contours, key=cv2.contourArea)
    if cv2.contourArea(region) < max(30, current.size * 0.001):
        return None
    x, y, w, h = cv2.boundingRect(region)
    if w * h > current.size * 0.9:
        return None
    return x, y, x + w, y + h


class BoxEditor:
    """Store half-open pixel edges so a full-frame box maps exactly to width 1."""

    def __init__(self):
        self.frozen = False
        self.box = None
        self.drag = None

    def freeze(self, frame, proposal):
        self.height, self.width = frame.shape[:2]
        self.frozen = True
        self.box = proposal
        self.drag = None

    def resume(self):
        self.frozen = False
        self.box = self.drag = None

    def mouse(self, event, x, y, flags, userdata):
        if not self.frozen:
            return
        x = max(0, min(self.width - 1, x))
        y = max(0, min(self.height - 1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.box:
                x1, y1, x2, y2 = self.box
                for px, ax in ((x1, x2-1), (x2-1, x1)):
                    for py, ay in ((y1, y2-1), (y2-1, y1)):
                        if abs(px-x) <= 6 and abs(py-y) <= 6:
                            self.drag = ("resize", ax, ay)
                            return
            self.drag = ("resize", x, y)
            self.box = None
        elif event == cv2.EVENT_RBUTTONDOWN and self.box:
            self.drag = ("move", x, y, self.box)
        elif self.drag and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            kind, ax, ay = self.drag[:3]
            if kind == "resize":
                self.box = (min(ax, x), min(ay, y), max(ax, x)+1, max(ay, y)+1)
            else:
                x1, y1, x2, y2 = self.drag[3]
                dx = min(self.width-x2, max(-x1, x-ax))
                dy = min(self.height-y2, max(-y1, y-ay))
                self.box = (x1+dx, y1+dy, x2+dx, y2+dy)
            if event != cv2.EVENT_MOUSEMOVE:
                self.drag = None


def normalize_box(frame, box):
    if box is None:
        raise ValueError("请先拖动鼠标框选物体")
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and x2-x1 >= 3 and y2-y1 >= 3):
        raise ValueError("框过小或越界，请重画")
    return [(x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height]


def save_sample(directory, frame, label, box):
    coords = normalize_box(frame, box) if label else [0, 0, 0, 0]
    annotation = {"class_id": label, "bbox_xywh_norm": coords}
    json_bytes = (json.dumps(annotation, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    txt_bytes = (str(label) + " " + " ".join(f"{v:.9f}" for v in coords) + "\n").encode("ascii")
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    images, labels = directory / "images", directory / "labels"
    for folder in (images, labels):
        folder.mkdir(parents=True, exist_ok=True)
    index = max((int(p.stem) for folder in (images, labels) for p in folder.iterdir()
                 if p.stem.isdecimal()), default=0) + 1
    stem = f"{index:06d}"
    image = images / f"{stem}.jpg"
    created = []
    # Publish the image last. Never overwrite another session's annotations.
    try:
        for path, payload in ((labels / f"{stem}.json", json_bytes),
                              (labels / f"{stem}.txt", txt_bytes), (image, data.tobytes())):
            with path.open("xb") as stream:
                created.append(path)
                stream.write(payload)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return image


def preview(frame, editor, split, label, motion, proposal):
    canvas = frame.copy()
    box = editor.box if editor.frozen else proposal
    if box:
        x1, y1, x2, y2 = box
        color = (30, 240, 90) if editor.frozen else (0, 200, 255)
        cv2.rectangle(canvas, (x1, y1), (x2-1, y2-1), color, 2)
        if editor.frozen:
            for x in (x1, x2-1):
                for y in (y1, y2-1):
                    cv2.circle(canvas, (x, y), 4, color, -1)
    mode = "FROZEN" if editor.frozen else "LIVE"
    line = f"{mode} | {split} | class {label} | motion {'on' if motion else 'off'}"
    help_text = "Drag: box  Right: move  S: save  Esc: resume" if editor.frozen else "Space: freeze  T: split  M: motion  Q: quit"
    for y, text in ((22, line), (canvas.shape[0]-10, help_text)):
        scale = max(0.3, min(0.58, canvas.shape[1] / 900))
        for color, weight in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="0")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--motion", "--motion-assist", action="store_true", help="启用帧差初选框")
    args = parser.parse_args()
    names = [line.strip() for line in args.labels.read_text(encoding="utf-8-sig").splitlines()]
    if not 2 <= len(names) <= 10 or not all(names) or names[0] != "背景" or len(set(names)) != len(names):
        parser.error("需要 2 至 10 个唯一类别，第 0 类必须是背景")
    directory = args.out_dir
    if directory.name not in SPLITS:
        directory = directory / "train"
    source = int(args.source) if args.source.isdecimal() else args.source
    is_file = isinstance(source, str) and "://" not in source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"无法打开视频源 {source}")
    print(__doc__)
    print("  ".join(f"{i}={name}" for i, name in enumerate(names)))
    print("输出目录", directory)
    editor = BoxEditor()
    label, motion = 1, args.motion
    previous = proposal = frame = None
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = 1 / fps if is_file and math.isfinite(fps) and fps > 0 else 1 / 30
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(WINDOW, editor.mouse)
        while True:
            start = time.monotonic()
            if not editor.frozen:
                ok, new_frame = cap.read()
                if not ok:
                    if frame is None:
                        raise RuntimeError("未读取到有效帧")
                    print("视频已结束或连接中断")
                    break
                frame = new_frame
                if motion:
                    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (7, 7), 0)
                    proposal = motion_roi(previous, gray)
                    previous = gray
                else:
                    previous = proposal = None
            elif not is_file:
                # Drain the live stream so resuming does not show buffered old frames.
                cap.grab()
            cv2.imshow(WINDOW, preview(frame, editor, directory.name, label, motion, proposal))
            delay = max(1, round(1000 * (interval - (time.monotonic() - start)))) if is_file else 1
            key = cv2.waitKey(15 if editor.frozen else delay) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 27:
                if not editor.frozen:
                    break
                editor.resume()
                previous = None
            elif key == ord("t"):
                directory = directory.parent / SPLITS[(SPLITS.index(directory.name)+1) % len(SPLITS)]
                print("输出目录", directory)
            elif key == ord("m"):
                motion = not motion
                previous = None
                if not motion:
                    proposal = None
            elif key == ord("r"):
                editor.box = editor.drag = None
            elif key in (32, ord("c")) and not editor.frozen:
                editor.freeze(frame, proposal)
            elif ord("1") <= key <= ord("9"):
                if key - ord("0") < len(names):
                    label = key - ord("0")
                    print("当前类别", names[label])
                else:
                    print("标签文件中没有此类别")
            elif key == ord("0") or (editor.frozen and key in (10, 13, ord("s"))):
                chosen = 0 if key == ord("0") else label
                try:
                    saved = save_sample(directory, frame, chosen, editor.box)
                except (ValueError, OSError) as error:
                    print(error)
                    continue
                print(f"已保存 {saved}  {names[chosen]}")
                editor.resume()
                previous = None
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
