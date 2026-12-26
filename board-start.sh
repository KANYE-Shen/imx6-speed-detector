#!/bin/bash
# Launch the board application from the desktop or from an SSH login.
set -eu
cd -- "$(dirname -- "$(readlink -f "$0")")"
export DISPLAY="${DISPLAY:-:0}"
export LANG=C.UTF-8
export LC_ALL=C.UTF-8
umask 077
exec 9>.board.lock
flock -n 9 || { echo '测速程序已经在运行，请查看实验箱屏幕。'; exit 1; }
cam=
for f in /sys/class/video4linux/video*/name; do
    [ -r "$f" ] || continue
    node=$(basename "$(dirname "$f")")
    [ -c "/dev/$node" ] || continue
    driver=$(basename "$(readlink -f "$(dirname "$f")/device/driver")")
    if [ "$driver" = uvcvideo ] || grep -iq 'usb.*cam' "$f"; then
        cam=${node#video}
        break
    fi
done
if [ -z "$cam" ]; then
    echo '没有找到 USB 摄像头，请插好后再启动。' >&2
    exit 2
fi
if ! grep -qi beeper /sys/class/input/event1/device/name; then
    echo 'event1 不是实验箱蜂鸣器，请核对输入设备。' >&2
    exit 3
fi
echo "USB: /dev/video$cam | $(cat "/sys/class/video4linux/video$cam/name") | DISPLAY=$DISPLAY"
echo $$ >.board.pid
exec ./app/build/imx6_speed_detector --source "$cam" --real-hw --threads 2 --live-track "$@"
