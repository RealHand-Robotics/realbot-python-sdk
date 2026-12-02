# 在 macOS 上连接灵巧手

Mac 通过 USB 适配器连接手的 CAN 总线。下列组合已在真机上验证。安装命令均在本仓库根目录运行，O30 需要 Python 3.10 或更新版本。

| 已测型号 | USB 适配器 | SDK 使用的通道 |
| --- | --- | --- |
| L6 左手、O6 右手、L20 左手 | XCAN-USB，经 MacCAN 使用经典 CAN，1 Mbit/s | `pcan` 后端，已测通道为 `PCAN_USBBUS1` |
| O30 右手 | Com Equipment CANFD Analyser，USB ID 为 `a8fa:8598` | 按 USB 序列号选择设备，默认 CAN FD 通道为 `0` |

## L6、O6、L20 的经典 CAN 连接

安装与当前 Mac 和 Python 架构匹配的 MacCAN PCBUSB 库，使 `python-can` 能加载 `libPCBUSB.dylib`。实测使用 PCBUSB 0.13。[MacCAN PCBUSB 发布页](https://github.com/mac-can/PCBUSB-Library/releases)

```bash
python -m pip install .
python scripts/probe_mac_hand.py ports --backend pcan
```

从输出选择 XCAN-USB 对应的通道。以下命令读取 L6 左手的当前位置和设备信息。换手后将 `--model` 改为对应的 `O6` 或 `L20`，`--side` 也要与实物一致。

```bash
python scripts/probe_mac_hand.py read --model L6 --side left --backend pcan --port PCAN_USBBUS1
```

在应用中可使用同一通道读取位置。

```python
from realhand import L6

with L6(side="left", interface_type="pcan", interface_name="PCAN_USBBUS1") as hand:
    hand.stop_polling()
    sample = hand.angle.get_blocking(timeout_ms=2000)
    print(sample.angles.to_list())
```

## O30 的 CAN FD 连接

使用 Homebrew 安装系统库 `libusb`。安装 `macos-canfd` 扩展时，pip 会同时安装 O30 协议驱动和 USB 传输依赖。

```bash
brew install libusb
python -m pip install '.[macos-canfd]'
gsusb-canfd list
```

在列表里找到 `a8fa:8598` 的 CANFD Analyser，将它的 USB 序列号填到下方的 `YOUR_ADAPTER_SERIAL`。也可以运行 `system_profiler SPUSBDataType`，在该适配器条目中查看序列号。机械手本身的序列号可在连接后用 `get_device_info()` 读取。

```bash
python scripts/probe_mac_hand.py read --model O30 --side right --backend gsusb --port YOUR_ADAPTER_SERIAL
```

以下示例读取 O30 的型号、左右手和全部 20 个位置。传输层配置的仲裁速率为 1 Mbit/s，数据速率为 5 Mbit/s。

```python
from realhand import O30
from realhand.hand.o30.macos import macos_canfd_transport

with O30(side="right", transport=macos_canfd_transport(serial="YOUR_ADAPTER_SERIAL")) as hand:
    info = hand.get_device_info(timeout=2.0)
    print(info.model, info.side.value, info.serial_number)
    positions = hand.get_angles(timeout=2.0)
    for name, raw in zip(hand.joint_names(), positions.raw, strict=True):
        print(name, raw)
```

默认使用 PyUSB 找到的 `libusb-1.0.dylib`。若库装在自定义目录，可以在第一次创建连接时给 `macos_canfd_transport` 传入 `libusb_path="/absolute/path/to/libusb-1.0.dylib"`，命令行对应 `--libusb-path`。Homebrew 安装的库位于 `$(brew --prefix libusb)/lib/libusb-1.0.dylib`。

### 位置控制的实机验证范围

在 O30 右手上，测试逐次写入一个执行器的位置目标，覆盖了 14 个屈伸轴和 6 个旋转、翻滚或侧摆轴。全部 20 轴均读到对应的位置变化，并在测试后恢复各自的初始目标。

应用层的 `O30.set_angles()` 一次提交全部 20 个位置目标。逐轴实测验证了每个执行器对单槽命令的响应。整手批量写入调用的协议编码和反馈另有离线测试。关节顺序、单位以及 Linux 下的 SocketCAN FD 接入方式见 [O30 接入说明](o30.md)。
