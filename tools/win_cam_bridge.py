"""Serve one Windows camera to web browsers and OpenCV clients in WSL2."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

import cv2

PREVIEW = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>摄像头预览</title><style>body{background:#10161a;color:white;text-align:center;
font:16px system-ui}img{max-width:100%;max-height:80vh}a{color:#8ce4ef}</style>
<h2>摄像头实时预览</h2><img src="/video" alt="摄像头画面"><p>
<a href="/video">MJPEG 视频流</a></p></html>""".encode("utf-8")


def candidate_hosts(host):
    if host != "0.0.0.0":
        return [host]
    addresses = {"127.0.0.1"}
    try:
        addresses.update(item[4][0] for item in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    if sys.platform == "win32":
        # Include virtual vEthernet adapters even when hostname resolution omits them.
        try:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                 "(Get-NetIPAddress -AddressFamily IPv4 -AddressState Preferred).IPAddress"],
                capture_output=True, timeout=5, check=True,
            )
            for line in result.stdout.decode("ascii", errors="ignore").splitlines():
                try:
                    addresses.add(str(IPv4Address(line.strip())))
                except ValueError:
                    continue
        except (OSError, subprocess.SubprocessError):
            pass
    return sorted(addresses - {"0.0.0.0"})


def open_camera(args):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture()
        try:
            if cap.open(args.cam, backend):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
                cap.set(cv2.CAP_PROP_FPS, args.fps)
                ok, frame = cap.read()
                if ok and frame is not None:
                    return cap, frame
        except cv2.error as error:
            print(f"Camera backend {backend}: {error}", file=sys.stderr)
        cap.release()
    raise RuntimeError(f"无法读取摄像头 {args.cam}，请检查索引、权限和占用情况")


class FrameHub:
    """Share one encoded frame. A slow client skips frames without blocking capture."""

    def __init__(self):
        self.condition = threading.Condition()
        self.sequence = 0
        self.jpeg = None
        self.closed = False

    def publish(self, image, quality):
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        with self.condition:
            self.jpeg = data.tobytes()
            self.sequence += 1
            self.condition.notify_all()

    def next_frame(self, previous):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.sequence != previous)
            return self.sequence, None if self.closed else self.jpeg

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


class StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(PREVIEW)))
            self.end_headers()
            self.wfile.write(PREVIEW)
            return
        if path != "/video":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "close")
        self.end_headers()
        self.connection.settimeout(10)
        sequence = 0
        try:
            while True:
                sequence, jpeg = self.server.hub.next_frame(sequence)
                if jpeg is None:
                    self.wfile.write(b"--frame--\r\n")
                    break
                header = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                self.wfile.write(header.encode("ascii"))
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (ConnectionError, TimeoutError, socket.timeout):
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--quality", type=int, default=80)
    args = parser.parse_args()
    if not (0 < args.port <= 65535 and 1 <= args.quality <= 100 and
            min(args.fps, args.width, args.height) > 0 and args.cam >= 0):
        parser.error("请检查摄像头编号、端口、画面尺寸、帧率与 JPEG 质量 (1-100)")
    with ThreadingHTTPServer((args.host, args.port), StreamHandler) as server:
        server.hub = FrameHub()
        cap, frame = open_camera(args)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        try:
            server.hub.publish(frame, args.quality)
            worker.start()
            print(f"Camera {args.cam}: {frame.shape[1]}x{frame.shape[0]}, Ctrl+C 停止")
            print("本服务无身份验证，请仅在可信网络使用。候选地址受防火墙和 WSL2 网络模式影响。")
            for address in candidate_hosts(args.host):
                url = f"http://{address}:{args.port}"
                print(f"预览 {url}/    OpenCV {url}/video", flush=True)
            failures = 0
            while True:
                start = time.monotonic()
                ok, frame = cap.read()
                if ok and frame is not None:
                    failures = 0
                    server.hub.publish(frame, args.quality)
                else:
                    failures += 1
                    if failures >= max(10, args.fps * 3):
                        raise RuntimeError("摄像头连续读取失败")
                time.sleep(max(0, 1 / args.fps - (time.monotonic() - start)))
        except KeyboardInterrupt:
            print("推流已停止")
        finally:
            server.hub.close()
            cap.release()
            if worker.is_alive():
                server.shutdown()
                worker.join()


if __name__ == "__main__":
    main()
