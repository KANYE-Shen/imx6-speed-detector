# i.MX6 桌面目标测速与超速报警

用一只 USB 摄像头追踪桌面上的单个目标。在 i.MX6 上，ncnn 负责识别，OpenCV 跟踪目标中心，Qt 显示轨迹与速度。滤波后的速度达到 **30 cm/s** 时，四盏 LED 和蜂鸣器同步报警；短按 **KEY1** 即可复位。

| 正常跟踪 · 1.2 cm/s | 超速报警 · 31.1 cm/s |
| :---: | :---: |
| ![鼠标的绿色检测框、中心轨迹与实时速度](assets/imx6-tracking.png) | ![超速红框、四灯全亮和蜂鸣器鸣叫](assets/imx6-alarm.png) |

两张图均来自实验箱的 800×480 屏幕，已裁去顶部成员信息栏。本次验收中，鼠标读数达到 **622.0 px/s**，按默认比例尺 **20 px/cm** 换算为 **31.1 cm/s**。四灯同步闪烁，蜂鸣器间歇鸣叫，短按一次 KEY1 后全部停止。定量测量前请用同一平面上的直尺标定当前机位。

## 快速开始

仓库已包含五分类模型和中文标签，无需先训练。首次使用请在实验箱上克隆项目，或将整个目录复制到板端：

```bash
git clone https://github.com/KANYE-Shen/imx6-speed-detector.git
cd imx6-speed-detector
```

- **首次编译**：按 [板端编译与设备检查](#board-build) 构建程序。已部署的实验箱可直接运行 `./board-start.sh`。
- **设置完成者**：在项目根目录创建 UTF-8 文本文件 `.members.local`，第一行写入 `姓名甲 学号甲 | 姓名乙 学号乙`。文件仅保存在本机，修改后重启程序即可。
- **桌面开发**：可使用 `--mock-hw` 配合摄像头或录像测试，参见下方 WSL2 和 macOS 编译步骤。

## 实验箱验收

1. **接入摄像头。** 先关闭占用摄像头或指示灯的自带演示，再运行 `./board-start.sh`。检查底栏的摄像头路径（本机为 `/dev/video2`）、“模型已加载”和右侧的“i.MX6 实机 · 就绪”。
2. **观察轨迹。** 固定摄像头，先把一只鼠标单独放在画面中央，等绿框出现后沿桌面平移。画面会显示类别、置信度和轨迹，右侧同步更新当前速度与历史最大速度。
3. **触发报警。** 快速滑动鼠标。默认在滤波后的当前速度首次达到阈值时触发，红框和横幅保持显示。LED1～4 同时亮、蜂鸣器响约 200 ms，再同时灭、静音约 200 ms，循环至手动解除。
4. **按 KEY1 复位。** 屏幕提示“KEY1 已复位”，四灯熄灭，蜂鸣器停止，峰值清零。也可以点击“重置峰值 / 解除报警”。若复位时仍在超速，程序会等目标减速至阈值以下或轨迹重置后再接受下一次超速。

**为什么峰值超过阈值却没有报警？** 历史峰值记录单次最高读数，报警判定使用新采样的当前速度。旧版默认连续 3 帧达标才报警，因此短暂越线可能只更新峰值。现在默认确认帧数为 1，保留平滑滤波；如需抑制偶发峰值，可在“调参”中增加确认帧数。修改阈值不会追溯触发历史峰值。

## 项目结构

以下命令均从仓库根目录执行。训练方案、硬件接口、标定方法和分阶段验收清单见 [PLAN.md](PLAN.md)。

| 路径 | 用途 |
| --- | --- |
| `board-start.sh` | 自动选择 UVC 摄像头、检查蜂鸣器、启用实机外设及异步跟踪，防止重复启动 |
| `tools/` | Windows 摄像头桥接、采集标注和离线评估 |
| `train/` | 双头网络训练、随机权重和正式权重导出 |
| `models/` | 中文标签、转换后的参数和权重 |
| `app/` | Qt5、OpenCV、ncnn 与硬件抽象层，构建输出放在 `app/build/` |
| `assets/` | 实验箱正常跟踪、超速报警截图 |
| `tests/alarm_test.cpp` | 使用模拟外设验证阈值、声光节拍、锁存与复位 |
| `third_party/` | 本地依赖源码、构建和安装目录 |
| `data/`、`checkpoints/`、`eval_results/` | 本地数据、训练检查点和评估结果 |

### 模型与基线

模型采用 PyTorch `MobileNetV2DualHead`，经 ONNX（opset 11）导出为 ncnn 格式。类别顺序为 **0 背景、1 水杯、2 水瓶、3 手机、4 鼠标**。板端只需要 `models/model.param`、`models/model.bin` 和 `models/labels_zh.txt`，另附 `model.onnx` 与 `best.pt` 用于转换和微调。

[模型版本 b63726d](https://github.com/KANYE-Shen/imx6-speed-detector/blob/b63726d/README.md) 在 500 张 COCO 测试图上报告的结果如下。现场使用时，画面内同时出现多件物品、手部遮挡或快速移动都可能引起错框或分类跳变。

- **分类**：准确率 75.40%；鼠标 F1 为 0.844，手机 F1 为 0.750，背景 F1 为 0.838、召回率为 88.0%。
- **定位**：前景框 mIoU 为 48.50%，IoU ≥ 0.5 时的框召回率为 53.00%。
- **部署**：564,873 个参数，`model.bin` 约 2.13 MiB，ncnn 与 PyTorch 前向输出最大绝对误差为 `8.34e-7`。
- 网络输入固定为 `192×192×3` RGB，分类头输出类别 logits，回归头保留 `6×6` 空间特征输出归一化框 `(cx, cy, w, h)`。测速默认启用 `0.12s` 滑动时间窗、`15 px/s` 静止死区、EMA 指数平滑（α=0.35）和单帧达阈值报警，默认比例尺 `20.0 px/cm`、报警阈值 `30.0 cm/s`（更换机位高度或分辨率后须重新标定）。

---

## 使用说明（界面操作、命令行参数与工具速查）

### 1. Qt5 主界面操作说明

程序启动后进入全汉化工控仪表界面（默认优先加载 `WenQuanYi Zen Hei` 中文字体，全程由 `QPainter` 抗锯齿渲染）：

- **标题与状态栏**：800×480 实验箱使用全屏布局，顶部显示两位完成者的姓名学号，底部显示视频源、模型状态、跟踪帧率和推理耗时。大屏布局还在底部显示完成者信息。
- **跟踪 FPS 与推理 ms**：板端启动脚本启用 `--live-track`。ncnn 异步输出类别、置信度和目标框；两次推理之间，程序用 176×132 灰度图做相邻帧模板匹配，按原图上的中心位移测速。FPS 表示界面每秒接收的跟踪帧数，ms 表示最近一次模型前向推理耗时，不能把跟踪帧率当作模型推理帧率。
- **左侧实时视频画布**：
  - **检测框与中心点**：正常状态下为翠绿色边框，触发超速报警后变为加粗鲜红色边框，画面四周显示闪烁红框并弹出底部报警横幅。
  - **运动轨迹线**：自动绘制最近 32 个有效采样点的渐变透明度轨迹折线；目标连续丢失达到阈值（默认 5 帧）或间隔超过 `0.5s` 时自动清空旧轨迹，防止目标重新入画产生瞬移伪高速。
  - **目标浮动标签**：框旁实时显示 `<中文类别> <置信度%> | <当前速度 cm/s>`（例如 `鼠标 94.2% | 26.8 cm/s`）。
  - **缺模型/断流保护**：视频断开时显示中文提示并自动重连。若提示模型未加载，检查 `models/model.param` 和 `models/model.bin` 后重启应用。
- **右侧测速与控制面板**：
  - **当前速度 / 历史最大速度**：大字号实时显示 `cm/s`，副行同步显示 `px/s` 与当前识别目标信息。
  - **报警阈值（`cm/s`）与平面比例尺（`px/cm`）**：支持运行中直接修改数值，立即生效。
  - **测速滤波**：默认勾选，使用 0.12 s 滑窗、15 px/s 死区和 EMA。默认确认帧数为 1，可在“调参”中调高以减少短时峰值误报。取消勾选后用原始帧间差分，始终单帧判警。
  - **调参按钮**：弹出高级实时调参窗口，支持在线微调 **滑动时间窗 (`0.001~0.5s`)**、**静止死区 (`px/s`)**、**EMA 平滑系数 (`0~1`)**、**连续超速确认帧数** 与 **丢帧重置帧数**。
  - **外设状态分组框**：实时展示当前 HAL 模式（`Mock 模拟` / `i.MX6 实机`）、LED1～4 全亮或全灭、蜂鸣器鸣叫或静音。红色横幅仍在时，灯灭和静音可能只是声光循环的间歇。
  - **重置峰值 / 解除报警**：屏幕按钮与实体 KEY1 都能清零峰值并解除声光报警。历史最大速度只记录峰值，判警依据是每次新算出的当前速度；修改阈值不会追溯触发旧峰值。
  - **暂停 / 继续**：暂停画面更新以便截图，已触发的声光报警仍会持续，KEY1 和屏幕按钮均能消警。继续时重置测速轨迹。本地视频播放完毕后自动循环。

### 2. C++ 主程序命令行参数速查表

可执行文件路径：`./app/build/imx6_speed_detector`（查看帮助：`./app/build/imx6_speed_detector --help`）

| 参数 | 默认值 | 取值范围 / 类型 | 说明 |
| --- | --- | --- | --- |
| `--source` | `0` | 整数索引 / `.mp4` 路径 / HTTP URL | 视频源：纯数字按本地摄像头索引打开，其余按视频文件或 `http://<ip>:8080/video` MJPEG 流打开 |
| `--param` | `models/model.param` | 文件路径 | `ncnn` 模型结构文件路径 |
| `--bin` | `models/model.bin` | 文件路径 | `ncnn` 模型权重文件路径 |
| `--labels` | `models/labels_zh.txt` | 文件路径 | UTF-8 中文类别标签文件（第 0 行固定为 `背景`） |
| `--members` | `.members.local` 首行，缺省显示“未设置” | 字符串 | 覆盖本地完成者信息，仅本次运行生效 |
| `--px-per-cm` | `20.0` | `1.0 ~ 500.0` | 桌面平面标定比例尺（每厘米对应的图像像素数） |
| `--threshold` | `30.0` | `1.0 ~ 500.0` | 超速报警阈值（单位：`cm/s`） |
| `--conf-thresh` | `0.45` | `0.0 ~ 1.0` | 前景目标检出置信度下限（低于该值或预测为第 0 类时视为无前景目标） |
| `--threads` | `2` | 正整数 | `ncnn` 前向推理线程数（i.MX6 Cortex-A9 推荐设为 `2`） |
| `--live-track` | 直接运行默认关闭，板端脚本开启 | 开关标志 | 本地摄像头使用异步检测与帧间模板跟踪；文件和网络流仍逐帧推理 |
| `--no-filter` | 未开启（默认开滤波） | 开关标志 | 启动时直接关闭滑窗/死区/EMA 滤波，使用原始帧间差分测速 |
| `--real-hw` | ARMv7 默认启用 | 开关标志 | 强制启用 `Imx6HardwareHAL` 控制四灯和蜂鸣器、读取 `gpio-keys`（与 `--mock-hw` 互斥） |
| `--mock-hw` | x86_64 / arm64 默认启用 | 开关标志 | 强制启用 `MockHardwareHAL` 模拟外设状态（与 `--real-hw` 互斥） |

### 3. Python 工具链与训练脚本速查表

| 脚本 | 典型用法 | 核心功能说明 |
| --- | --- | --- |
| `tools/win_cam_bridge.py` | `python tools/win_cam_bridge.py --cam 0 --port 8080` | Windows 侧零 Flask 依赖读取摄像头，提供 `/` 网页预览与 `/video` MJPEG 流供 WSL2 拉取 |
| `tools/prepare_coco_dataset.py` | `python3 tools/prepare_coco_dataset.py --workers 24` | 自动从官方 COCO 2017 筛选并做摄像头近景隔离裁剪，一键生成 4,600 张 5 类单目标数据集（含桌面/人手强负样本） |
| `tools/collect_dataset.py` | `python3 tools/collect_dataset.py --source 0 --out-dir data/train` | 半自动采集标注：`1~9` 选前景类、`空格/c` 冻结画框、`s/回车` 保存 `.jpg+.json+.txt`、`0` 一键保存纯背景、`m` 开关帧差候选框、`t` 切换 `train/val/test` |
| `train/model.py` | `python3 train/model.py` | 自检 `MobileNetV2DualHead` 输入输出维度、ImageNet 前 11 模块预训练对齐与参数量（5 类共 `564,873` 参数，约 `2.15 MiB`） |
| `train/train.py` | `python3 train/train.py --data-dir data --epochs 50 --device auto --export-dir models` | 自动识别 `musa`（摩尔线程）/ `cuda` / `mps` / `cpu`，支持 `--pretrained`、`--resume models/best.pt` 微调与训后一键导出 |
| `tools/eval_metrics.py` | `python3 tools/eval_metrics.py --ckpt models/best.pt --data-dir data/test` | 输出整体准确率、各类别 Precision/Recall/F1、混淆矩阵、前景 `mIoU` 并将错例叠框图导出至 `eval_results/bad_cases/` |
| `train/export_ncnn.py` | `python3 train/export_ncnn.py --ckpt models/best.pt --out-dir models` | 导出并校验 `opset=11` ONNX（支持 `--dummy` 随机冒烟），优先调用 `onnx2ncnn`，未装时自动回退 `pnnx` 生成 `model.param/bin` 并做 `ncnn` 精度比对 |

### 4. 自定义姓名学号、检测类别与平面比例尺

1. **修改姓名与学号**：在项目根目录编辑 `.members.local`，或临时传入 `--members "姓名甲 学号甲 | 姓名乙 学号乙"`。命令行优先，文件已被 Git 忽略。
2. **自定义检测物体类别**：编辑 `models/labels_zh.txt`（保持 UTF-8 无空行，**第 0 行必须固定为 `背景`**），采集数据后重新训练，并在导出命令中将 `--num-classes` 设为总行数。
3. **标定平面比例尺 `px_per_cm`**：将一把已知长度 `L`（cm）的直尺平放在摄像头正下方的桌面运动平面上，在摄像头原图（非缩放后的界面截图）中量取直尺两端像素距离 `D`（px），则 `px_per_cm = D / L`（例如 `20 cm` 对应 `400 px` 时填入 `20.0`）。

---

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

### 直接使用内置预训练权重（或用随机权重验证导出链路）

仓库 `models/` 目录已自带训练好的 `model.param`、`model.bin`、`model.onnx`、`best.pt` 与 `labels_zh.txt`（5 类），**日常运行可直接跳到下方 `cmake` 编译步骤，无需编译 `onnx2ncnn`！**（因此编译 `ncnn` 时若暂不改模型，甚至可设 `-DNCNN_BUILD_TOOLS=OFF` 省去 Protobuf 依赖）。

仅当你想单独验证 Python 随机权重导出链路时，才在临时输出目录运行（避免覆盖 `models/` 下的正式预训练模型）：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -r train/requirements.txt
cat -n models/labels_zh.txt
python3 train/export_ncnn.py --dummy --num-classes 5 --out-dir /tmp/dummy_models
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
  --px-per-cm 20.0 \
  --threshold 30.0
```

macOS 使用系统提供的逻辑核心数，可直接读本机摄像头。

```bash
cmake -S app -B app/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$(echo "$CMAKE_PREFIX_PATH" | tr ':' ';')"
cmake --build app/build -j"$(sysctl -n hw.ncpu)"
./app/build/imx6_speed_detector --source 0 --param models/model.param \
  --bin models/model.bin --labels models/labels_zh.txt \
  --px-per-cm 20.0 --threshold 30.0
```

验收时观察视频连续刷新、模型加载与推理成功、中文叠加正常、模拟硬件模式可退出。随机模型可能始终输出背景，不能据此评价识别精度或测速效果。

### 正式模型的录像对照

将一段已知运动轨迹的录像放在 `data/replay.mp4`，先运行默认滤波组，关窗后再运行原始差分组。两次使用同一标定比例和阈值。若视频按处理速度读取，以相同时间戳的离线回放作为定量依据。

```bash
./app/build/imx6_speed_detector --source data/replay.mp4 --mock-hw --px-per-cm 20 --threshold 30
./app/build/imx6_speed_detector --source data/replay.mp4 --mock-hw --px-per-cm 20 --threshold 30 --no-filter
```

`--conf-thresh` 是前景置信度阈值，默认 0.45，范围 0～1。`--threshold` 是速度阈值，单位 cm/s。它与 `--px-per-cm` 的允许范围均为 1～500。`--mock-hw` 与 `--real-hw` 互斥。

## ③ 公开数据集构建 / 自采微调、摩尔线程训练与模型替换

### 路线 A：一键构建公开 COCO 2017 桌面单目标数据集（摩尔线程 MThread / 本地通用）

无需下载 19 GB 全量 COCO 压缩包，`tools/prepare_coco_dataset.py` 只拉取官方标注索引与筛选出的单目标图像，自动执行非居中近景上下文裁剪并注入 70% 桌面/键盘/笔记本/人手强负样本（默认生成 `train 3,500 + val 600 + test 500 = 4,600` 张）：

```bash
# 1. 自动构建 5 类桌面数据集（背景 / 水杯 / 水瓶 / 手机 / 鼠标）
python3 tools/prepare_coco_dataset.py --out-dir data --workers 24

# 2. 在摩尔线程 vGPU (MUSA) / CUDA / Apple MPS 上一键训练并直接导出至 models/
python3 -m pip install pnnx torchvision  # 可选：用于预训练骨干与免 onnx2ncnn 直接转 ncnn
python3 train/train.py \
  --data-dir data \
  --labels models/labels_zh.txt \
  --device auto \
  --epochs 50 \
  --batch-size 64 \
  --lr 1.2e-3 \
  --save-dir checkpoints \
  --export-dir models
```

若想改成其他 COCO 类别（如遥控器 `remote`、运动球 `sports ball`、书本 `book`），可传 `--class-map "水杯=cup,遥控器=remote,手机=cell phone,鼠标=mouse" --write-labels`。

### 路线 B：实验摄像头自采或基于内置 `models/best.pt` 快速微调（推荐实机加分）

沿用第一节的 `SOURCE`，本机摄像头可设 `export SOURCE=0`。采集端需要能显示 OpenCV 窗口。可先用实验箱摄像头每类补采 40～80 张，加 `--resume models/best.pt` 微调 15 轮，用独立留出的现场测试集对比微调前后的结果。

```bash
python3 tools/collect_dataset.py --source "$SOURCE" --labels models/labels_zh.txt --out-dir data/train
```

**采集窗口操作**　按 `1`～`4` 选前景类别，按空格或 `c` 冻结。鼠标左键拖框或调整角点，右键拖动整个框，`r` 清框，回车或 `s` 保存。按 `0` 立即保存纯背景，不必画框。`m` 开关帧差候选框，仍需人工复核。`t` 轮换 train、val、test，切换前先换采集场次。冻结时按 Esc 放弃，按 `q` 退出。

1. 标签文件使用 UTF-8，每行一类，默认按零起始编号依次为 **0 背景、1 水杯、2 水瓶、3 手机、4 鼠标**。冻结类别顺序后再开始标注。
2. 每张正样本只放一个目标，紧贴可见轮廓画框。覆盖桌面四角、不同距离、弱光、反光、手部遮挡和运动模糊。训练目标为归一化 `cx cy w h`，中心和宽度除以图宽，纵向中心和高度除以图高。
3. 移走全部目标，采集空桌、阴影变化和非目标干扰，标为第 0 类。背景不参与定位损失，不要给背景画虚假的目标框。
4. 分时段独立采集验证集、测试集，避免同一段连拍跨集合。建议按场次约 7∶2∶1 划分，统计各类数量并抽查叠框。只用验证集选权重和阈值，最终测试集保留到定版。

```bash
python3 tools/collect_dataset.py --source "$SOURCE" --labels models/labels_zh.txt --out-dir data/val
python3 tools/collect_dataset.py --source "$SOURCE" --labels models/labels_zh.txt --out-dir data/test
```

**标注自检**　分目录模式下，训练和验证目录均须存在。采集器为 `data/train/images/000001.jpg` 同时写入 `data/train/labels/000001.json` 和 `000001.txt`。一行 `4 0.50 0.40 0.20 0.30` 表示鼠标中心在图宽的 50%、图高的 40%，框宽高分别占 20%、30%。采集器将背景写作类别 0 和四个零。手工导入时也接受空 TXT 或单独一行 `0`，不能缺文件。修正错标时同步修改两份文件，读取时同名 JSON 优先于 TXT，字段为 `class_id` 和 `bbox_xywh_norm`。多框 TXT 只保留面积最大的前景框。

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
python3 train/export_ncnn.py --ckpt checkpoints/best.pt --num-classes 5 --out-dir models
if [ ! -s models/model.param ] || [ ! -s models/model.bin ] || \
   [ models/model.onnx -nt models/model.param ] || [ models/model.onnx -nt models/model.bin ]; then
  onnx2ncnn models/model.onnx models/model.param models/model.bin
fi
ls -lh models/model.param models/model.bin models/labels_zh.txt
```

转换失败时停止部署。用相同样本对照 PyTorch 与 ncnn 的类别、置信度和框坐标，再按第二节重启应用。`model.param`、`model.bin` 和 `labels_zh.txt` 成套交付，避免新旧文件混用。修改类别时同步调整类别数、重训并重新导出。

<a id="board-build"></a>

## ④ i.MX6 实验箱本机编译和实机报警

### 已有开发库的实验箱

本机为 Ubuntu 18.04、ARMv7 NEON 硬浮点，已安装 Qt 5.9.5、OpenCV 3.2 和 ncnn 20210111。首次构建或更新源码后，在板端项目根目录执行以下命令。如果旧版本仍在运行，请先正常退出。

```bash
mkdir -p app/build
(
  cd app/build &&
  cmake .. -DOpenCV_DIR=/usr/share/OpenCV -Dncnn_DIR=/usr/lib/cmake/ncnn \
    -DCMAKE_BUILD_TYPE=Release -DUSE_IMX6_HW=ON &&
  make -j1
)
```

确认构建成功后，执行 `./board-start.sh`。两个库路径要显式指定，避免 CMake 优先找到 `/usr/local` 中不匹配的 OpenCV 配置。

### 验证报警逻辑（可选）

使用上一步配置好的构建目录。该测试用固定轨迹和模拟外设验证单帧越线、恰好达到阈值、三帧确认、声光同步、报警锁存，以及复位后先减速再超速的行为。无需打开摄像头，不会点灯或发声。

```bash
(
  cd app/build &&
  cmake .. -DBUILD_TESTING=ON &&
  cmake --build . --target alarm_test &&
  ctest --output-on-failure
)
```

### 其他 Ubuntu 18.04 板卡：缺少开发库时准备编译环境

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
ls -l /dev/ledtest /dev/input/event1 /dev/input/event3 /dev/video2
for n in /sys/class/video4linux/video*/name /sys/class/input/event*/device/name; do
  printf '%s: ' "$n"; cat "$n"
done
cat /proc/bus/input/devices
ls -l models/model.param models/model.bin models/labels_zh.txt
```

本机外接 UVC 摄像头是 `/dev/video2`，四灯共用 `/dev/ledtest`，蜂鸣器是 `/dev/input/event1`（`beeper`），面板按键是 `/dev/input/event3`（`gpio-keys`）。摄像头和按键由名称或驱动自动查找；蜂鸣器固定使用 event1，脚本发现设备身份不符时会停止启动。若按键不可读，仍可通过屏幕按钮消警。换板后先核对节点和桌面用户的设备权限，再运行：

```bash
chmod +x board-start.sh app/build/imx6_speed_detector
./board-start.sh
```

本机脚本启动主程序时传入 `--source 2 --real-hw --threads 2 --live-track`。可在脚本后追加 `--px-per-cm`、`--threshold` 及对应数值。报警时对 `/dev/ledtest` 的索引 0～3 逐路发出同一开关指令。KEY1 实测为 `EV_KEY / KEY_HOME (102)`，程序只处理按下事件（值 1），忽略松开和长按连发。

**标定示例**　在采集原图中测得 20 cm 标尺长 400 px，则传入 `--px-per-cm 20.0`。沿标尺直线移动目标，用通过已知距离的时间复核平均速度。更换摄像头、分辨率或高度后重新测量。

**安全退出验收**：分别在报警中关闭窗口、按 Ctrl+C（SIGINT）、从另一终端发送 SIGTERM。三条路径均须无条件调用 `hw->shutdown()`，熄灭 LED1～4，并向蜂鸣器写入 `EV_SND/SND_BELL value=0`。信号处理函数只置位，由 Qt 定时器每 50 ms 轮询，主线程执行清理，事件循环返回后再次调用关闭函数兜底。重复调用须安全。SIGKILL、断电或驱动写入失败无法依赖这条清理路径，验收时需实际观察灯和蜂鸣器。

用 `board-start.sh` 启动后，如需测试 SIGTERM，在第二个终端进入项目根目录，确认进程号并仅对本次演示的应用进程发送信号。

```bash
ps -eo pid,user,args | grep '[i]mx6_speed_detector'
APP_PID=$(cat .board.pid)
if [[ "$APP_PID" =~ ^[1-9][0-9]*$ ]] &&
   [[ "$(readlink -f "/proc/$APP_PID/exe")" == "$(readlink -f app/build/imx6_speed_detector)" ]]; then
  kill -TERM "$APP_PID"
fi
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
- 各自在仓库根目录维护 `.members.local`。发布实机截图前裁去成员信息栏，避免把个人信息写入提交历史。
