# PiPER 采集与控制平台（Linux 原生版）

纯 Linux 原生通过 **SocketCAN (`can0`) + `pyAgxArm`** 连接 AgileX PiPER 机械臂（固件 S-V1.8-3），通过 **SDL2 (`pygame-ce`)** 读取 Xbox / 通用手柄，通过 **`ffmpeg + V4L2`** 采集双路相机，完成示教录制、保界平滑轨迹优化回放，并导出 **LeRobot** 数据集。XYZ 与关节遥操作均为纯本地解算（无需 ROS 2 / MoveIt Servo）。

> 如需 Windows 原生版，请切换到本仓库的 `main` 分支。

## 系统依赖（Ubuntu / Debian）

```bash
sudo apt update
sudo apt install -y ffmpeg python3-tk can-utils iproute2
```

确保当前用户在 `video` 与 `input` 用户组中（便于访问相机与手柄设备）：

```bash
sudo usermod -aG video,input "$USER"
```

## 安装 Python 依赖

使用 Python 3.12 与 [`uv`](https://docs.astral.sh/uv/)，依赖由 `uv.lock` 固定：

```bash
uv sync --locked
```

## 启用 SocketCAN 与检查连接

1. 插入 USB-CAN 适配器后拉起 `can0`（1 Mbps）：

   ```bash
   chmod +x scripts/setup_can.sh
   ./scripts/setup_can.sh
   ```

2. 验证 PiPER 反馈帧：

   ```bash
   uv run --frozen python -X utf8 check_piper.py
   ```

可选环境变量：
- `PIPER_CAN_CHANNEL`：指定 SocketCAN 通道名（默认 `can0`）。
- `PIPER_CAN_SERIAL`：多台同型号 `1d50:606f` USB-CAN 适配器同时接入时，按序列号精确绑定。
- `PIPER_CAN_ANY=1`：使用非 `1d50:606f`（如 PCAN / Kvaser / `vcan0`）适配器时跳过 VID/PID 过滤。

## 相机配置

默认在 `capture/settings.json` 中使用 `/dev/v4l/by-id/...` 路径，也可直接通过环境变量覆盖（无需改文件）：

```bash
ls -l /dev/v4l/by-id/
export PIPER_CAM_FRONT=/dev/v4l/by-id/你的主视角相机
export PIPER_CAM_ASTRA=/dev/v4l/by-id/你的第三视角相机
```

## 启动控制台

打开示教采集与遥操作窗口：

```bash
uv run --frozen python -X utf8 piper_gui.py --capture
```

直接打开轨迹优化与回放窗口：

```bash
uv run --frozen python -X utf8 piper_gui.py --replay
```

## 手柄遥操作

- **XYZ 档（纯 Linux 本地解算）**：普通满杆目标 **100 mm/s**、精细（按住 `RB`）**35 mm/s**、角速度 **0.40 rad/s**、单轴上限 **30 °/s**，保留发送前 FCL 自碰撞路径检查、4° 跟随护栏与软限位保护（接近边界/碰撞时原位保持，支持反向退回）。
- **关节档**：普通 **30 °/s**、精细 **12 °/s**。
- 支持任意安全关节姿态下原位接管 CAN 控制，无需先手动拖回零位。

## 轨迹优化与重录

点击「重新生成」使用逐点偏移不超过 0.4° 的有界加速度平滑。已有方案保留其原始节点，不会自动改写。抓放附近保留时间；人工纠错帧和手选保留段继续保留原关节点。

首次打开录制时夹爪默认跟随原开度，此模式不保证夹持力。选择「确认抓放事件 · 设定力」后，可在表格中删除误判、编辑时间与目标开度，再确认使用；支持部分闭爪。

回放时序与整段自碰撞预检由单个后台工作线程计算并复用模型；CAN 线程仅快速核对当前设备限位与当前路径。

## 源码结构与测试

- `piper_controls.py`：单一 CAN 连接管理、指令执行与安全急停处理。
- `piper_can_link.py` / `piper_transport.py`：原生 Linux SocketCAN 校验与通道配置。
- `scripts/setup_can.sh`：一键配置并拉起 `can0`（1 Mbps）。
- `capture/`：采集、SDL2 手柄遥操作、轨迹优化、回放与 LeRobot 导出。
- `piper_ws_original/`：XYZ 策略、长按 A 复位、速度积分与运动学模块（来源见 [ORIGIN.md](piper_ws_original/ORIGIN.md)）。
- `tests/`：离线回归测试。

运行测试：

```bash
uv run --frozen python -X utf8 -m unittest discover -s tests -v
```
