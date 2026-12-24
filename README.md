# i.MX6 桌面目标识别与超速报警

固定相机俯拍桌面，识别画面中的单个主要目标，利用检测框中心随时间的位移估算平面速度。Qt5 窗口显示中文类别、检测框、速度和报警状态。桌面端用模拟外设调试，i.MX6 端驱动 LED1 和蜂鸣器。

**使用前提**　以下命令从完整项目的根目录执行。使用不同版本的脚本或应用时，先通过 `--help` 核对参数。训练与实机验收见 [PLAN.md](PLAN.md)。

| 路径 | 用途 |
| --- | --- |
| `tools/` | Windows 摄像头桥接、采集标注和离线评估 |
| `train/` | 双头网络训练、随机权重和正式权重导出 |
| `models/` | 中文标签、转换后的参数和权重 |
| `app/` | Qt5、OpenCV、ncnn 与硬件抽象层，构建输出放在 `app/build/` |
| `assets/` | 可提交的示意图等小型资源 |
| `third_party/` | 本地依赖源码、构建和安装目录 |
| `data/`、`checkpoints/`、`eval_results/` | 本地数据、训练检查点和评估结果 |

示例按 **4 类含背景** 配置。网络输入为 192×192，分类头判断类别，回归头定位前景。测速使用真实时间差、滑动窗口、静止死区和指数平滑。示例中每厘米对应 20 像素，报警阈值为 30 cm/s，换机位后须重新标定。

## ① Windows 摄像头推流至 WSL2

摄像头由 Windows 打开，WSL2 通过 HTTP 读取，无需 USBIPD 或重启 WSL。关闭占用摄像头的应用，允许桌面应用访问摄像头。在 Windows 项目根目录打开 PowerShell。

```powershell
pip install opencv-python
python tools/win_cam_bridge.py --cam 0 --host 0.0.0.0 --port 8080 --width 640 --height 480 --fps 30
```

若 pip 与 python 指向不同环境，使用 `python -m pip install opencv-python`。保持推流窗口运行。先在 Windows 打开 `http://127.0.0.1:8080/`。如需放行，在另一个管理员 PowerShell 中执行一次下列命令。服务监听全部网卡，仅在可信网络使用，条件允许时将来源进一步限制到 WSL 地址。

```powershell
New-NetFirewallRule -DisplayName "IMX6 Camera 8080" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8080 -RemoteAddress LocalSubnet
```

WSL2 默认 NAT 模式下用默认网关作为 Windows 地址。在后续运行应用的同一 Bash 终端执行。

```bash
ip route | awk '/default/ {print $3}'
WIN_IP=$(ip route | awk '/default/ {print $3; exit}')
printf '预览 http://%s:8080/\n' "$WIN_IP"
export SOURCE="http://$WIN_IP:8080/video"
```

浏览器访问 `http://<win_ip>:8080/` 验证预览，应用传 `--source http://<win_ip>:8080/video`。下文用 `"$SOURCE"` 自动替换地址。镜像网络可尝试 `export SOURCE=http://127.0.0.1:8080/video`。预览正常但应用打不开时，检查是否误用了首页、OpenCV 是否支持视频流，以及防火墙规则是否覆盖 WSL 网段。演示结束按 Ctrl+C 停止推流，可在管理员 PowerShell 执行 `Remove-NetFirewallRule -DisplayName "IMX6 Camera 8080"` 撤销规则。

## ② WSL2 与 macOS 编译、转换和冒烟验证

### WSL2 Ubuntu 20.04 / 22.04

```bash
sudo apt update
sudo apt install -y build-essential git cmake pkg-config qtbase5-dev libopencv-dev \
  libprotobuf-dev protobuf-compiler fonts-wqy-zenhei fontconfig python3-pip python3-venv
protoc --version
fc-cache -f
fc-match -f '%{family}\n' 'WenQuanYi Zen Hei:lang=zh-cn'
printf 'DISPLAY=%s WAYLAND_DISPLAY=%s\n' "$DISPLAY" "$WAYLAND_DISPLAY"
ls -ld /mnt/wslg
```

字体匹配结果应包含文泉驿正黑。Qt5 使用 X11 时检查 `DISPLAY`，使用 Wayland 时检查 `WAYLAND_DISPLAY`。两者均为空时先确认 Windows 的 `wsl --version` 列出了 WSLg，且当前是图形会话。最终以窗口内姓名、类别中文均无方框为准。

### macOS

```bash
brew install cmake qt@5 opencv ncnn
export CMAKE_PREFIX_PATH="$(brew --prefix qt@5):$(brew --prefix opencv):$(brew --prefix ncnn)"
export SOURCE=0
command -v onnx2ncnn
```

首次运行允许终端访问摄像头。若 Homebrew 已停供 Qt5，使用已安装的 Qt 5.15 开发包，将其 `clang_64` 目录加入 `CMAKE_PREFIX_PATH`，保留 OpenCV 路径。若 ncnn 配方缺失或未提供转换器，执行 `brew install protobuf`，再走下方源码流程。已有转换器和 ncnn 开发包可跳过源码编译。

### 从源码安装 ncnn 和转换工具

选择包含 [onnx2ncnn 的 20240410 版](https://github.com/Tencent/ncnn/blob/20240410/tools/onnx/CMakeLists.txt)。Protobuf 开发库和 `protoc` 必须在配置前可用，否则即使开启工具选项也可能跳过转换器。以下在 WSL2 或 macOS 执行，安装范围限于项目。

```bash
mkdir -p third_party
git clone --depth 1 --branch 20240410 --recursive https://github.com/Tencent/ncnn.git third_party/ncnn
JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
cmake -S third_party/ncnn -B third_party/ncnn-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/third_party/ncnn-install" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DNCNN_BUILD_TOOLS=ON \
  -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_VULKAN=OFF
cmake --build third_party/ncnn-build --target install -j"$JOBS"
export CMAKE_PREFIX_PATH="$PWD/third_party/ncnn-install:$CMAKE_PREFIX_PATH"
export PATH="$PWD/third_party/ncnn-install/bin:$PWD/third_party/ncnn-build/tools/onnx:$PATH"
command -v onnx2ncnn
```

重复构建可跳过克隆。新终端要重新执行环境变量设置。若找不到转换器，检查配置日志中的 Protobuf 警告，补齐依赖后重新配置并构建。旧版 CMake 可能提示未使用兼容策略变量。

### 用随机权重验证链路

以下虚拟环境供桌面验证。项目要求 Python 3.9 及以上。Ubuntu 20.04 默认 Python 3.8，可先安装可用的 Python 3.9 或更新版本及对应 venv 包，用该解释器替换下方第一条命令中的 python3。正式训练使用第三节对应设备的环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -r train/requirements.txt
cat -n models/labels_zh.txt
python3 train/export_ncnn.py --dummy --num-classes 4 --out-dir models
```

随机导出会使用与正式模型相同的文件名，已有正式权重时先另行保存。导出脚本依次查找 `--onnx2ncnn` 指定的路径、环境变量 `ONNX2NCNN_BIN` 和系统 PATH。ONNX 输入为 `input`，输出为 `cls_logits` 与 `bbox_pred`。若仅生成 `models/model.onnx`，或转换输出比 ONNX 旧，执行以下命令。

```bash
onnx2ncnn models/model.onnx models/model.param models/model.bin
```

确认两份输出均非空、转换日志没有不支持的算子。WSL2 编译并运行如下。

```bash
test -s models/model.param && test -s models/model.bin && test -s models/labels_zh.txt
cmake -S app -B app/build -DCMAKE_BUILD_TYPE=Release
cmake --build app/build -j$(nproc)
./app/build/imx6_speed_detector \
  --source "$SOURCE" \
  --param models/model.param \
  --bin models/model.bin \
  --labels models/labels_zh.txt \
  --members "姓名1 学号1 | 姓名2 学号2" \
  --px-per-cm 20.0 \
  --threshold 30.0
```

macOS 使用系统提供的逻辑核心数，可直接读本机摄像头。

```bash
cmake -S app -B app/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(echo "$CMAKE_PREFIX_PATH" | tr ':' ';')"
cmake --build app/build -j"$(sysctl -n hw.ncpu)"
./app/build/imx6_speed_detector --source 0 --param models/model.param \
  --bin models/model.bin --labels models/labels_zh.txt \
  --members "姓名1 学号1 | 姓名2 学号2" --px-per-cm 20.0 --threshold 30.0
```

验收时观察视频连续刷新、模型加载与推理成功、中文叠加正常、模拟硬件模式可退出。随机模型可能始终输出背景，不能据此评价识别精度或测速效果。

### 正式模型的录像对照

将一段已知运动轨迹的录像放在 `data/replay.mp4`，先运行默认滤波组，关窗后再运行原始差分组。两次使用同一标定比例和阈值。若视频按处理速度读取，以相同时间戳的离线回放作为定量依据。

```bash
./app/build/imx6_speed_detector --source data/replay.mp4 --mock-hw --px-per-cm 20 --threshold 30
./app/build/imx6_speed_detector --source data/replay.mp4 --mock-hw --px-per-cm 20 --threshold 30 --no-filter
```

`--conf-thresh` 是前景置信度阈值，默认 0.45，范围 0～1。`--threshold` 是速度阈值，单位 cm/s。它与 `--px-per-cm` 的允许范围均为 1～500。`--mock-hw` 与 `--real-hw` 互斥。

## ③ 采集、训练、独立评估与正式模型替换

### 采集与划分

沿用第一节的 `SOURCE`，本机摄像头可设 `export SOURCE=0`。采集端需要能显示 OpenCV 窗口。

```bash
python3 tools/collect_dataset.py --source "$SOURCE" --labels models/labels_zh.txt --out-dir data/train
```

**采集窗口操作**　按 `1`、`2` 或 `3` 选类，按空格或 `c` 冻结。鼠标左键拖框或调整角点，右键拖动整个框，`r` 清框，回车或 `s` 保存。按 `0` 立即保存纯背景，不必画框。`m` 开关帧差候选框，仍需人工复核。`t` 轮换 train、val、test，切换前先换采集场次。冻结时按 Esc 放弃，按 `q` 退出。

1. 标签文件使用 UTF-8，每行一类，按零起始编号依次为 **0 背景、1 魔方、2 小车、3 水杯**。冻结类别顺序后再开始标注。
2. 每张正样本只放一个目标，紧贴可见轮廓画框。覆盖桌面四角、不同距离、弱光、反光、手部遮挡和运动模糊。训练目标为归一化 `cx cy w h`，中心和宽度除以图宽，纵向中心和高度除以图高。
3. 移走全部目标，采集空桌、阴影变化和非目标干扰，标为第 0 类。背景不参与定位损失，不要给背景画虚假的目标框。
4. 分时段独立采集验证集、测试集，避免同一段连拍跨集合。建议按场次约 7∶2∶1 划分，统计各类数量并抽查叠框。只用验证集选权重和阈值，最终测试集保留到定版。

```bash
python3 tools/collect_dataset.py --source "$SOURCE" --labels models/labels_zh.txt --out-dir data/val
python3 tools/collect_dataset.py --source "$SOURCE" --labels models/labels_zh.txt --out-dir data/test
```

**标注自检**　分目录模式下，训练和验证目录均须存在。采集器为 `data/train/images/000001.jpg` 同时写入 `data/train/labels/000001.json` 和 `000001.txt`。一行 `2 0.50 0.40 0.20 0.30` 表示小车中心在图宽的 50%、图高的 40%，框宽高分别占 20%、30%。采集器将背景写作类别 0 和四个零。手工导入时也接受空 TXT 或单独一行 `0`，不能缺文件。修正错标时同步修改两份文件，读取时同名 JSON 优先于 TXT，字段为 `class_id` 和 `bbox_xywh_norm`。多框 TXT 只保留面积最大的前景框。

### 选择训练设备

使用 Python 3.9 及以上。将 `data/` 和同一份标签同步到训练机，保持目录结构。先检查设备，再观察训练日志实际采用的后端。

| 平台 | 环境准备与检查 | 设备参数 |
| --- | --- | --- |
| 摩尔线程 vGPU | 使用课程镜像中互相匹配的驱动、MUSA、PyTorch 和 `torch_musa`。执行 `python3 -c "import torch, torch_musa; print(torch.musa.is_available())"` | `--device auto` 或明确指定 `--device musa` |
| NVIDIA | 安装匹配驱动的 CUDA 版 PyTorch。执行 `python3 -c "import torch; print(torch.cuda.is_available())"` | `--device cuda` |
| Apple 芯片 | 使用原生 arm64 Python 和支持 MPS 的 PyTorch。执行 `python3 -c "import torch; print(torch.backends.mps.is_available())"` | `--device mps` |

设备检查应返回 `True`。厂商镜像先核对 `train/requirements.txt`，避免用通用轮子覆盖已配套的 torch。已有兼容后端时执行以下命令，指定设备时将 `auto` 替换为表中对应值。

```bash
python3 -m pip install -r train/requirements.txt
python3 train/train.py --data-dir data --labels models/labels_zh.txt \
  --epochs 60 --batch-size 32 --lr 1e-3 --device auto --save-dir checkpoints
```

自动选择顺序为 MUSA、CUDA、MPS、CPU。检查日志中的实际设备。`checkpoints/history.csv` 记录各轮总损失、准确率、IoU 和得分，验证准确率与验证 IoU 的算术平均值创新高时保存 `best.pt`，每轮更新 `last.pt`。显存不足时先减小批量并记录改动。训练完成后确认 `checkpoints/best.pt` 存在。

### 独立测试与错例复盘

在训练环境执行。这里的 `--data-dir` 直接指向含 `images/` 和 `labels/` 的独立测试目录。

```bash
python3 tools/eval_metrics.py --help
python3 tools/eval_metrics.py --ckpt checkpoints/best.pt --data-dir data/test \
  --labels models/labels_zh.txt --out-dir eval_results
```

查看 `eval_results/report.txt` 和 `metrics.json`。脚本取最大 logit 对应的类别，桌面应用还会按置信度过滤，二者的前景检出数可能不同。

| 结果 | 复盘方法 |
| --- | --- |
| 分类准确率 | 全部正确分类数除以样本总数，另列各类样本数，防止大量背景掩盖漏检 |
| 混淆矩阵 | `confusion_matrix.csv` 和 `confusion_matrix.json` 的行是真值，列是预测。分别统计背景被误报为前景、前景被判为背景的数量 |
| 前景 mIoU | 对真实前景样本逐张计算预测框与真值框的交并比，再取平均。误分类前景也计入，另查 `class_correct_IoU@0.5` 了解分类和定位同时达标的比例 |
| `bad_cases/` | 错类或真实前景 IoU 低于 0.5 时保存图片。对照预测与真值，区分错类、漏检、偏框和标注错误。按光照、遮挡和运动模糊分组补采 |

### 导出与替换

在有转换器的桌面端使用同一标签顺序和最佳检查点。需要自动校验检查点中的类别名称和顺序时，在导出命令末尾追加 `--labels models/labels_zh.txt`。先关闭应用，保存上一版模型组合。

```bash
python3 train/export_ncnn.py --ckpt checkpoints/best.pt --num-classes 4 --out-dir models
if [ ! -s models/model.param ] || [ ! -s models/model.bin ] || \
   [ models/model.onnx -nt models/model.param ] || [ models/model.onnx -nt models/model.bin ]; then
  onnx2ncnn models/model.onnx models/model.param models/model.bin
fi
ls -lh models/model.param models/model.bin models/labels_zh.txt
```

转换失败时停止部署。用相同样本对照 PyTorch 与 ncnn 的类别、置信度和框坐标，再按第二节重启应用。`model.param`、`model.bin` 和 `labels_zh.txt` 成套交付，避免新旧文件混用。修改类别时同步调整类别数、重训并重新导出。

## ④ i.MX6 实验箱本机编译和实机报警

### 准备 Ubuntu 18.04 与 Cortex-A9

在实验箱图形终端运行。将源码与三份定版文件传到板端，保留根目录相对路径。勿复制桌面构建缓存。旧系统如遇软件源失效，先使用课程提供的镜像源。

```bash
uname -m
dpkg --print-architecture
grep -m1 Features /proc/cpuinfo
sudo apt update
sudo apt install -y build-essential cmake git qtbase5-dev libopencv-dev fonts-wqy-zenhei
cmake --version
```

预期为 `armv7l`、`armhf` 且特性包含 `neon`。以下采用本机硬浮点编译，使用兼容 Ubuntu 18.04 常见 CMake 3.10 的目录式命令。若项目所需最低版本更高，先升级 CMake。转换在桌面完成，板端关闭工具和示例，内存不足时改为 `-j1`。

```bash
mkdir -p third_party/ncnn-build app/build
git clone --depth 1 --branch 20240410 --recursive https://github.com/Tencent/ncnn.git third_party/ncnn
export CMAKE_PREFIX_PATH="$PWD/third_party/ncnn-install"
ARM_FLAGS="-mcpu=cortex-a9 -march=armv7-a -mfpu=neon -mfloat-abi=hard"
(
  cd third_party/ncnn-build &&
  cmake ../ncnn -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$CMAKE_PREFIX_PATH" \
    -DCMAKE_C_FLAGS="$ARM_FLAGS" -DCMAKE_CXX_FLAGS="$ARM_FLAGS" \
    -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_VULKAN=OFF &&
  make -j2 && make install
)
(
  cd app/build &&
  cmake .. -DCMAKE_BUILD_TYPE=Release &&
  make -j2
)
grep USE_IMX6_HW app/build/CMakeCache.txt
grep -E -- '-march=armv7-a|-mfpu=neon|-mfloat-abi=hard' app/build/CMakeFiles/*/flags.make
```

`app/CMakeLists.txt` 识别 `armv7l` 后自动启用 `USE_IMX6_HW=ON` 与 `-march=armv7-a -mfpu=neon -mfloat-abi=hard`。核对缓存和编译参数，交叉编译时还应确认工具链的目标架构和板端库路径。该选项决定硬件模式的默认值，实机命令仍显式传入 `--real-hw`。

### 检查设备并启动

```bash
ls -l /dev/ledtest /dev/input/event1 /dev/video0
cat /proc/bus/input/devices
ls -l models/model.param models/model.bin models/labels_zh.txt
```

核实 `event1` 对应支持声音事件的蜂鸣器，设备编号可能变化。节点缺失先检查驱动，权限不足可按下例临时使用 sudo。长期使用建议为指定节点配置用户组和 udev 权限。若 sudo 无法连接图形会话，优先改用已获设备权限的桌面用户运行。

```bash
sudo ./app/build/imx6_speed_detector \
  --source 0 \
  --real-hw \
  --threads 2 \
  --members "姓名1 学号1 | 姓名2 学号2"
```

该简写依赖根目录下的默认模型路径。按标定结果追加 `--px-per-cm` 和 `--threshold`。先测静止，再测低速与持续超速。默认连续 3 帧达到或超过阈值后锁存报警，LED1 亮，蜂鸣器响 200 ms、停 200 ms 循环。速度回落或连续丢失 5 帧不会清除锁存。手动清警后确认灯灭、蜂鸣器停止。

**标定示例**　在采集原图中测得 20 cm 标尺长 400 px，则传入 `--px-per-cm 20.0`。沿标尺直线移动目标，用通过已知距离的时间复核平均速度。更换摄像头、分辨率或高度后重新测量。

**安全退出验收**：分别在报警中关闭窗口、按 Ctrl+C（SIGINT）、从另一终端发送 SIGTERM。三条路径均须无条件调用 `hw->shutdown()`，熄灭 LED1，并向蜂鸣器写入 `EV_SND/SND_BELL value=0`。信号处理函数只置位，由 Qt 定时器每 50 ms 轮询，主线程执行清理，事件循环返回后再次调用关闭函数兜底。重复调用须安全。SIGKILL、断电或驱动写入失败无法依赖这条清理路径，验收时需实际观察灯和蜂鸣器。

测试 SIGTERM 时在第二个终端先确认进程号，仅对本次演示的应用进程发送信号。

```bash
ps -eo pid,user,args | grep '[i]mx6_speed_detector'
read -r -p "输入应用进程号（非 sudo 进程） " APP_PID
if [[ "$APP_PID" =~ ^[1-9][0-9]*$ ]]; then sudo kill -TERM "$APP_PID"; fi
```

## ⑤ 双人 Git 协作

| 分支 | 职责 |
| --- | --- |
| `main` | 通过双方复核、可演示的稳定基线 |
| `feat/model-train` | 数据规范、采集、训练、评估、权重导出 |
| `feat/qt-imx6-app` | 视频接入、中文界面、测速、硬件和安全退出 |

在已克隆且配置好 `origin` 的仓库中执行。首次创建分支时，应用同学将下例分支名换成自己的。已有分支使用 `git switch 分支名`。旧版 Git 可用 `git checkout` 和 `git checkout -b`。

```bash
git switch main
git pull --ff-only origin main
git switch -c feat/model-train
```

完成一项可验证的改动后，按文件暂存。以下以算法分支为例。

```bash
git status --short
git add train/model.py models/labels_zh.txt
git diff --cached --stat
git diff --cached --check
git commit -m "对齐双头输出与中文类别顺序"
git fetch origin
git merge origin/main
git push -u origin HEAD
```

解决冲突后重新验证再推送。向 `main` 发起 PR，写明运行命令、测试平台、结果和未测项。队友核对类别顺序、输入预处理、输出名称与框格式，复跑冒烟验证后合并。双方再切回 `main` 并执行 `git pull --ff-only origin main`。

- 数据、视频、训练检查点、构建目录和临时评估结果不入库。用共享存储分发权重并记录版本、标签和校验值。双方确认需要随仓库发布的小模型才执行 `git add -f models/model.param models/model.bin`。
- 标签和资源占位文件正常提交，可用 `git ls-files models/labels_zh.txt assets/.gitkeep` 检查两行路径。忽略规则不会自动取消历史跟踪。
- 队友拉取后先在启动命令中将 `--members "姓名1 学号1 | 姓名2 学号2"` 换成真实信息，保留引号。若要更改未传参数时的默认值，在 `app/src/main.cpp` 的 `parseOptions` 中找到 `members` 参数默认值，修改后重新编译，提交前确认姓名学号的公开范围。
