"""macOS USB transport for the Com Equipment gs_usb CAN FD Analyser."""

from __future__ import annotations

import errno
import math
from pathlib import Path
from threading import Lock

import usb.backend.libusb1
import usb.core
from gsusb_canfd import (
    DEFAULT_PID,
    DEFAULT_VID,
    BusConfig,
    CanFdBus,
    CanFrame,
    DeviceSelector,
    encode_frame,
)
from linkerbot_transport.canfd import CANFDMessage, PythonCANFDTransport
from linkerbot_transport.canfd.dispatcher import CANFDMessageDispatcher
from linkerbot_transport.canfd.types import dlc_to_length
from linkerbot_transport.errors import TimeoutError as TransportTimeoutError
from linkerbot_transport.errors import TransportError, ValidationError

__all__ = ["macos_canfd_transport"]

# PyUSB initializes and caches one libusb1 backend per process.
_libusb_lock = Lock()


def _load_libusb(path: Path | None) -> None:
    with _libusb_lock:
        if path is None:
            backend = usb.backend.libusb1.get_backend()
        else:
            backend = usb.backend.libusb1.get_backend(find_library=lambda _: str(path))
        if backend is None:
            raise TransportError(
                "Cannot load libusb-1.0. Install it or set libusb_path."
            )
        if path is not None and Path(backend.lib._name).resolve() != path:
            raise TransportError(
                f"PyUSB already loaded {backend.lib._name!s}, requested {path!s}"
            )


class _GsUsbBackend:
    def __init__(self, bus: CanFdBus) -> None:
        self.bus = bus

    def send(self, message: CANFDMessage, timeout_ms: int = 10) -> None:
        if timeout_ms < 0:
            raise ValidationError("timeout_ms must be non-negative")
        flags = 0x04 if message.frame_type is None else message.frame_type
        fd, brs = bool(flags & 0x04), bool(flags & 0x08)
        if flags & ~0x0C or (brs and not fd):
            raise ValidationError(f"Unsupported CAN frame flags {flags:#x}")
        if not fd and message.dlc > 8:
            raise ValidationError("Classic CAN frames cannot use DLC greater than 8")
        frame = CanFrame(
            id=message.arbitration_id,
            data=message.data.ljust(dlc_to_length(message.dlc), b"\x00"),
            extended=message.is_extended_id,
            fd=fd,
            brs=brs,
            channel=self.bus.channel,
        )
        # CanFdBus.send() has no per-transfer timeout. Use its wire codec and
        # endpoint directly. A tagged echo is discarded by the RX path.
        packet = encode_frame(frame, echo_id=1)
        if not self.bus.is_started():
            raise TransportError("gs_usb channel is closed")
        try:
            count = self.bus._device.write(
                self.bus.ep_out, packet, timeout=max(1, timeout_ms)
            )
        except usb.core.USBError as exc:
            if (
                isinstance(exc, usb.core.USBTimeoutError)
                or exc.errno == errno.ETIMEDOUT
            ):
                raise TransportTimeoutError(
                    "gs_usb write timed out", cause=exc
                ) from exc
            raise TransportError(f"gs_usb write failed: {exc}", cause=exc) from exc
        if count != len(packet):
            raise TransportError(f"Incomplete gs_usb write ({count}/{len(packet)})")

    def receive(self, max_frames: int = 64, timeout_ms: int = 10) -> list[CANFDMessage]:
        if max_frames < 1 or timeout_ms < 0:
            raise ValidationError("Invalid CAN receive bounds")
        # PyUSB treats a zero timeout as infinite. A bounded receive of one
        # frame lets the dispatcher deliver it immediately and poll again.
        frame = self.bus.receive(timeout=max(1, timeout_ms) / 1000)
        if frame is None or frame.channel != self.bus.channel:
            return []
        if frame.error or frame.overflow:
            raise TransportError(
                f"gs_usb bus error or overflow on channel {frame.channel}"
            )
        if frame.echo or frame.remote:
            return []
        stamp = frame.timestamp
        return [
            CANFDMessage(
                arbitration_id=frame.id,
                data=frame.data,
                is_extended_id=frame.extended,
                frame_type=(0x04 if frame.fd else 0) | (0x08 if frame.brs else 0),
                timestamp=round(stamp * 1_000_000)
                if stamp is not None and math.isfinite(stamp) and stamp >= 0
                else None,
            )
        ]

    def close(self) -> None:
        self.bus.close()


def macos_canfd_transport(
    serial: str, channel: int = 0, *, libusb_path: str | Path | None = None
) -> PythonCANFDTransport:
    """Select an A8FA:8598 adapter by USB serial and zero-based CAN channel.

    Pass the returned transport to O30(side, transport=...). USB opens when
    the hand opens. The nominal and data rates are 1 and 5 Mbit/s. Each SDK
    message chooses its own BRS flag. libusb_path can select an installed
    libusb-1.0 dylib before PyUSB initializes its process-wide backend.
    """
    if not isinstance(serial, str) or not serial.strip():
        raise ValidationError("Specify the USB serial number of the CAN FD adapter")
    if type(channel) is not int or not 0 <= channel <= 255:
        raise ValidationError("channel must be an integer between 0 and 255")
    path = None if libusb_path is None else Path(libusb_path).expanduser().resolve()
    serial = serial.strip()

    def open_dispatcher(on_bus_error):
        _load_libusb(path)
        bus = CanFdBus(
            DeviceSelector(
                vid=DEFAULT_VID, pid=DEFAULT_PID, serial=serial, channel=channel
            )
        )
        try:
            bus.open()
            if channel >= bus.channel_count():
                raise ValidationError(f"Adapter {serial} has no channel {channel}")
            bus.configure(BusConfig(bitrate=1_000_000, data_bitrate=5_000_000, fd=True))
            return CANFDMessageDispatcher(
                interface=_GsUsbBackend(bus),
                on_bus_error=on_bus_error,
                start_send_worker=False,
            )
        except BaseException:
            bus.close()
            raise

    return PythonCANFDTransport(
        f"{serial}:{channel}",
        "gsusb_canfd",
        bitrate=1_000_000,
        data_bitrate=5_000_000,
        dispatcher_factory=open_dispatcher,
    )
