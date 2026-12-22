# Realhand Python SDK

Realhand 灵巧手纯 Python SDK。

> **注意：** 本项目正在快速迭代中，API 可能会在版本间发生变化。

## 安装



从 Git 仓库安装：

```bash
# pip
pip install git+https://github.com/RealHand-Robotics/realbot-python-sdk.git

# uv
uv add "realhand @ git+https://github.com/RealHand-Robotics/realbot-python-sdk.git"
```

### A7 / A7 Lite 机械臂用户

A7 / A7 Lite 依赖 Pinocchio 进行运动学计算，需要额外安装 `kinetix`：

```bash
# pip
pip install "realhand[kinetix] @ git+https://github.com/RealHand-Robotics/realbot-python-sdk.git"

# uv
uv add "realhand[kinetix] @ git+https://github.com/RealHand-Robotics/realbot-python-sdk.git"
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

更多用法请参阅[完整文档](https://realhand-robotics.github.io/realbot-python-sdk-document/)。

## RealHand O30

```bash
python3 -m pip install --upgrade "realhand @ git+https://github.com/RealHand-Robotics/realbot-python-sdk.git"
```

使用 `from realhand import O30`。连接方式、20 关节顺序与控制接口见 [O30 文档](https://realhand-robotics.github.io/realbot-python-sdk-document/reference/o30/index.html)。
