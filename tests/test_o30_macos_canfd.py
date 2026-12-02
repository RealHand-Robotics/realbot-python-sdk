"""Offline macOS CAN FD tests; the fake USB device exchanges gs_usb packets."""

import struct
import subprocess
import sys
from queue import Empty, Queue
from types import SimpleNamespace

import pytest

from tests.test_o30_offline import MEASURED_V25, TARGET_FRAME, identity_bytes


def test_base_import_without_macos_extras():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules.update(dict.fromkeys(("usb", "gsusb_canfd", "linkerbot_transport", "linkerbot_hand")))
from realhand import L6, O6, L20, O30
assert "realhand.hand.o30.macos" not in sys.modules
""",
        ],
        check=True,
    )


@pytest.fixture
def mac():
    pytest.importorskip("linkerbot_hand")
    pytest.importorskip("gsusb_canfd")
    from realhand.hand.o30 import macos

    return macos


class MemoryUsb:
    def __init__(self):
        self.rx = Queue()
        self.requests = []
        self.modes = []
        self.disposals = 0

    def __iter__(self):
        class Interface(list):
            bInterfaceClass = 0xFF
            bInterfaceNumber = 0

        endpoints = [
            SimpleNamespace(bmAttributes=2, bEndpointAddress=x) for x in (0x81, 0x02)
        ]
        return iter([(Interface(endpoints),)])

    def is_kernel_driver_active(self, _interface):
        return False

    def ctrl_transfer(self, kind, request, value, index, data):
        import gsusb_canfd.protocol as p

        if kind == 0xC1:
            if request == p.BREQ_BT_CONST_EXT:
                limits = (1, 32, 1, 16, 16, 1, 256, 1)
                return struct.pack(
                    "<18I",
                    p.FEATURE_FD | p.FEATURE_HW_TIMESTAMP,
                    80_000_000,
                    *limits,
                    *limits,
                )
            assert request == p.BREQ_DEVICE_CONFIG
            return struct.pack("<4B2I", 0, 0, 0, 0, 1, 1)
        if request == p.BREQ_MODE:
            self.modes.append(struct.unpack("<II", data))
        return len(data)

    def read(self, endpoint, size, timeout):
        from usb.core import USBTimeoutError

        assert endpoint == 0x81 and timeout > 0
        try:
            return self.rx.get(timeout=timeout / 1000)
        except Empty:
            raise USBTimeoutError("timed out")

    def write(self, endpoint, data, timeout):
        from gsusb_canfd import CanFrame, decode_frame, encode_frame

        assert endpoint == 2 and 0 < timeout <= 10
        tx = decode_frame(data, hw_timestamp=False)
        assert tx.echo and tx.fd and not tx.extended and not tx.brs
        assert tx.channel == 0 and tx.id == 1
        self.rx.put(data)  # tagged local TX echo
        control, start, length = tx.data[:3]
        if control == 0x41:
            body = identity_bytes("O30", "right")
        elif control == 0x01:
            body = MEASURED_V25
        else:
            assert control in (0x0C, 0x89, 0x8A, 0x8B)
            body = bytes(25)
        self.requests.append(tx.data)
        response = tx.data[:3] + body[start : start + length]
        reply = CanFrame(id=0x401, data=response, fd=True)
        self.rx.put(encode_frame(reply) + struct.pack("<I", 123456))
        return len(data)


def test_usb_hand_roundtrip_and_reopen(mac, monkeypatch, tmp_path):
    from gsusb_canfd.protocol import MODE_FD, MODE_HW_TIMESTAMP, MODE_RESET, MODE_START
    from linkerbot_hand import CommandStage

    from realhand import O30

    device = MemoryUsb()
    loaded = []
    dylib = tmp_path / "libusb-1.0.dylib"

    def get_backend(find_library=None):
        loaded.append(find_library("usb-1.0") if find_library else None)
        return SimpleNamespace(lib=SimpleNamespace(_name=str(dylib)))

    def match(bus):
        selector = bus.selector
        assert (selector.vid, selector.pid, selector.serial, selector.channel) == (
            0xA8FA,
            0x8598,
            "SIM-SERIAL",
            0,
        )
        return device

    def dispose(obj):
        assert obj is device
        device.disposals += 1

    monkeypatch.setattr(mac.usb.backend.libusb1, "get_backend", get_backend)
    monkeypatch.setattr(mac.CanFdBus, "_match", match)
    monkeypatch.setattr("usb.util.dispose_resources", dispose)
    default = mac.macos_canfd_transport("SIM-SERIAL")
    explicit = mac.macos_canfd_transport("SIM-SERIAL", libusb_path=dylib)
    assert loaded == []
    for transport in (default, explicit, explicit):
        with O30("right", transport=transport) as hand:
            assert hand.get_device_info().serial_number == "SIM-O30-001"
            assert hand.get_angles().raw == tuple(range(0x10, 0x24))
            assert (
                hand.set_angles(range(0x40, 0x54)).wait(timeout=1)
                is CommandStage.ACKNOWLEDGED
            )
            # A 28-byte HOP command uses a 32-byte CAN FD wire DLC.
            assert device.requests[-1] == TARGET_FRAME.ljust(32, bytes(1))
            assert hand.get_angles().raw == tuple(range(0x10, 0x24))
    assert device.disposals == 3
    assert (
        device.modes == [(MODE_START, MODE_FD | MODE_HW_TIMESTAMP), (MODE_RESET, 0)] * 3
    )
    assert loaded == [None, str(dylib), str(dylib)]


def test_bad_channel_closes_partial_open(mac, monkeypatch):
    device = MemoryUsb()
    monkeypatch.setattr(mac, "_load_libusb", lambda path: None)
    monkeypatch.setattr(mac.CanFdBus, "_match", lambda self: device)
    disposed = []
    monkeypatch.setattr("usb.util.dispose_resources", disposed.append)
    with pytest.raises(Exception, match="no channel 1"):
        mac.macos_canfd_transport("SIM-SERIAL", 1).open()
    assert disposed == [device] and device.modes == []


def test_fd_flags_padding_echo_and_timestamp(mac):
    from gsusb_canfd import CanFrame, decode_frame
    from linkerbot_transport.canfd import CANFDMessage

    outputs = []
    usb_device = SimpleNamespace(
        write=lambda ep, data, timeout: outputs.append(data) or len(data)
    )
    bus = SimpleNamespace(
        channel=1, is_started=lambda: True, _device=usb_device, ep_out=2
    )
    backend = mac._GsUsbBackend(bus)
    message = CANFDMessage(0x12345, bytes(range(10)), dlc=9, frame_type=0x0C)
    backend.send(message)
    frame = decode_frame(outputs[0], hw_timestamp=False)
    assert (
        frame.extended and frame.fd and frame.brs and frame.echo and frame.channel == 1
    )
    assert frame.id == message.arbitration_id and frame.data == bytes(
        range(10)
    ) + bytes(2)
    frame.timestamp = 0.123456
    bus.receive = lambda timeout: frame
    assert backend.receive() == []
    frame.echo = False
    assert backend.receive()[0] == CANFDMessage(
        0x12345, frame.data, frame_type=0x0C, timestamp=123456
    )
    bus.receive = lambda timeout: CanFrame(id=1, data=b"", channel=1, error=True)
    with pytest.raises(mac.TransportError, match="bus error"):
        backend.receive()
