# PiPER 采集与控制平台

纯 Windows 本地通过 `pyAgxArm` 连接 PiPER 机械臂，进程内直读 Xbox XInput 手柄与双相机，完成示教采集、轨迹优化回放并导出 LeRobot 数据集。XYZ 与关节遥操作均在 Windows 本地运行（无需 WSL2 / ROS 2）。

## 平台与分支

本仓库按操作系统提供两个独立的原生分支（均不依赖 WSL2 / ROS 2）：

| 分支 | 适用系统 | CAN / 手柄 / 相机栈 | 拉取方式 |
| :--- | :--- | :--- | :--- |
| **`main`**（当前） | **Windows 原生** | `agx_cando` USB-CAN + 进程内 XInput + DirectShow (`ffmpeg`) | `git clone https://github.com/Steven04hub/piper-capture-console.git` |
| [**`linux`**](https://github.com/Steven04hub/piper-capture-console/tree/linux) | **Linux 原生** | SocketCAN (`can0`) + SDL2 (`pygame-ce`) + V4L2 (`ffmpeg`) | `git clone -b linux https://github.com/Steven04hub/piper-capture-console.git` |

> Linux 机器请直接切换到 [`linux` 分支](https://github.com/Steven04hub/piper-capture-console/tree/linux)，内含完整 Linux 依赖锁文件、一键拉起 `can0` 脚本 `scripts/setup_can.sh` 以及详细安装说明。

## 启动（Windows）

Windows 环境使用 Python 3.12 和 `uv`。主项目与数据导出环境分别通过各自的 `uv.lock` 固定 Python 依赖。

```powershell
uv sync --locked
uv run --frozen python -X utf8 piper_gui.py --capture
```

直接打开轨迹优化与回放窗口：

```powershell
uv run --frozen python -X utf8 piper_gui.py --replay
```

默认自动识别唯一接入的 PiPER USB-CAN（`VID 1D50 / PID 606F`）；若主机同时连接了多个同型号适配器，可通过环境变量 `PIPER_CAN_SERIAL` 指定序列号。

## 手柄遥操作

- **XYZ 档（默认纯 Windows 本地解算）**：普通满杆目标 **100 mm/s**、精细（按住 `RB`）**35 mm/s**、角速度 **0.40 rad/s**、单轴速度上限 **30 °/s**，保留发送前 FCL 自碰撞路径检查、4° 跟随护栏与软限位保护（接近边界/碰撞时原位保持，支持反向退回）。
- **关节档**：普通 **30 °/s**、精细 **12 °/s**。
- 支持任意安全关节姿态下原位接管 CAN 控制，无需先手动拖回零位。

## 轨迹优化与重录

点击「重新生成」使用逐点偏移不超过 0.4° 的加速度平滑。已有方案保留其原始节点，不会自动改写。抓放附近保留时间，不再冻结关节震动；人工纠错帧和手选保留段继续保留原关节点。加速度指标在相同节点和时间轴上比较。

首次打开录制时夹爪默认跟随原开度，此模式不保证夹持力。选择「确认抓放事件 · 设定力」后，可在表格中删除误判、编辑时间与目标开度，再确认使用；支持部分闭爪。模式和事件按原录制内容保存，重新平滑、缩短停顿、改倍率或重新打开时复用，并按原片时间换算。仅凭旧录制开度不能识别滑动与主动张爪，推断结果只作为候选。

回放时序与整段自碰撞预检由单个后台工作线程计算并复用模型。时序缓存可供预览；只有预检成功且轨迹及夹爪事件匹配的结果用于执行，失败结果单独显示。CAN 线程不再重复全轨迹预检，仅快速核对当前设备限位及当前路径。单独对齐起点只检查当前姿态到起点的路径。预检不包含未建模的桌面、插座或现场变化；真机回放仍采用当前反馈检查路径。

## 源码与文件

- `piper_controls.py` 管理单一 CAN 连接、指令执行和停止处理。
- `check_piper.py` 快速读取并打印当前 CAN 通道状态帧与六轴关节角，用于上线前连通性自检。
- `capture/` 保存采集、遥操作、轨迹优化、回放与导出实现。
- `tests/` 保存离线回归测试。
- `drivers/` 保存本地 CAN 插件源码及运行所需 DLL、OpenNI2 运行库。
- `piper_ws_original/` 保存移植使用的原工程模块，来源见 [ORIGIN.md](piper_ws_original/ORIGIN.md)。
- `camera_check/camera_intrinsics.json` 保存相机标定参考信息（序列号已脱敏）。
- `data/` 保存录制、视频和回放方案，独立于 Git 管理。

## 版本与安全说明

机器人 URDF、碰撞网格、依赖锁文件及本地 CAN 驱动随仓库提供。常用离线/连通性检查：

```powershell
# 1. 运行离线单元测试
uv run --frozen python -X utf8 -m unittest discover -s tests -v

# 2. 连通性自检（只读 CAN 反馈，不驱动机械臂）
uv run --frozen python -X utf8 check_piper.py
```
