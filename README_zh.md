# Realhand Python SDK

Realhand 灵巧手纯 Python SDK。

> **注意：** 本项目正在快速迭代中，API 可能会在版本间发生变化。

## 安装

macOS 已实测 L6、O6、L20 通过 XCAN-USB 和 MacCAN 连接，O30 通过 Com Equipment CANFD Analyser 连接。驱动安装、适配器选择和只读示例见 [macOS 接入指南](docs/macos.md)。

Linux 上使用 O30 时，请从此工作副本运行 `python -m pip install '.[o30]'`。SocketCAN FD 连接、20 关节读写和离线测试见 [O30 接入说明](docs/o30.md)。

从 Git 仓库安装：

```bash
# pip
pip install git+https://github.com/real-hand/realhand-python-sdk.git

# uv
uv add "realhand-py @ git+https://github.com/real-hand/realhand-python-sdk"
```

### A7 / A7 Lite 机械臂用户

A7 / A7 Lite 依赖 Pinocchio 进行运动学计算，需要额外安装 `kinetix`：

```bash
# pip
pip install realhand-py[kinetix]

# uv
uv add realhand-py --extra kinetix
```

> **Windows 用户**：Pinocchio 不支持 pip 安装，请使用 `conda install pinocchio -c conda-forge`。

## 快速开始

```python
from realhand import L6

with L6(side="left", interface_name="can0") as hand:
    # 握拳
    hand.angle.set_angles([0, 0, 0, 0, 0, 0])

    # 张开
    hand.angle.set_angles([100, 50, 100, 100, 100, 100])

    # 读取角度
    data = hand.angle.get_blocking(timeout_ms=100)
    print(f"当前角度：{data.angles.to_list()}")
```

更多用法请参阅[完整文档](https://docs.linkerhub.work/sdk/zh-cn/)。
