# PiPER XYZ v2 源码来源

本目录源自上游 `piper-smolvla-deploy` 工程（基线提交 `e2a97c3f96fb881716ae1dc3249ec3a536d980ad`）。原采集入口为 `start_demo.sh`，手柄运行路径为 `servo_bridge/cartesian_runtime.py` 的 `integrated-velocity` 模式。

本目录保留了 XYZ 策略、长按 A 返回、速度积分、候选节拍、关节指令校验和运动学模块。Python 导入使用本地包名。发送模块取自原文件的 `Worker` 类，Linux 程序入口和 `piper_sdk` 写入器由 Windows 适配层接替。原配置、固定工作位和 URDF 随代码保存。

Windows 入口位于 `capture/original_xyz.py`。它通过进程内 XInput 读手柄，通过 pyAgxArm 写关节和夹爪，默认使用纯 Windows 本地有界速度候选解算并保留发送前的 FCL 碰撞路径校验，不再依赖 WSL2 MoveIt Servo。

用 `uv run --frozen python -m capture.compare_moveit` 对比旧版位置滤波候选和新版 Servo 候选。该命令使用共同的虚拟输入，不连接机械臂。
