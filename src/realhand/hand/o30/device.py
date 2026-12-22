"""RealHand entry point for the O30 HOP protocol."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from realhand.exceptions import StateError, ValidationError

if TYPE_CHECKING:
    from linkerbot_hand import HandDevice


class O30:
    """An O30 connection. ``open()`` verifies identity before admitting commands.

    The ``device`` property exposes upstream HOP reads, commands, polling and
    snapshots. Methods use seconds and commands return observable handles.
    """

    def __init__(
        self,
        side: str,
        interface_name: str = "can0",
        interface_type: str = "socketcan",
        *,
        can_fd: bool = True,
        request_id: int | None = None,
        bitrate: int = 1_000_000,
        data_bitrate: int = 5_000_000,
        library_path: str | None = None,
        transport: Any = None,
    ) -> None:
        if side not in ("left", "right"):
            raise ValidationError("O30 side must be 'left' or 'right'")
        if type(can_fd) is not bool:
            raise ValidationError("can_fd must be a bool")
        if request_id is not None and (
            type(request_id) is not int or not 0 <= request_id <= 0x3FF
        ):
            raise ValidationError("O30 request_id must be an integer in 0..0x3ff")
        if interface_type not in ("socketcan", "libcanbus"):
            raise ValidationError(
                "O30 interface_type must be 'socketcan' or 'libcanbus'"
            )
        if interface_type == "libcanbus" and not can_fd:
            raise ValidationError("Use SocketCAN for classic CAN with O30")
        try:
            from linkerbot_hand import DeviceConfig, HandDevice, HandSide, TransportKind
            from linkerbot_transport.can import CANTransport
            from linkerbot_transport.canfd import (
                CANFDConfigOptions,
                CANFDTransport,
                SocketCANFDTransport,
            )
        except ModuleNotFoundError as error:
            if error.name not in {"linkerbot_hand", "linkerbot_transport"}:
                raise
            raise StateError(
                "Install the RealHand Python SDK with the 'o30' extra"
            ) from error

        from .transactions import O30ProtocolBackend

        if transport is None:
            if interface_type == "libcanbus":
                try:
                    index = int(interface_name)
                except (ValueError, TypeError) as error:
                    raise ValidationError(
                        "O30 libcanbus requires an analyser index, such as '0'"
                    ) from error
                transport = CANFDTransport(
                    device_index=index,
                    library_path=library_path,
                    config=CANFDConfigOptions(
                        nom_baud=bitrate, dat_baud=data_bitrate, frame_type=0x04
                    ),
                )
            elif can_fd:
                transport = SocketCANFDTransport(
                    interface_name, bitrate=bitrate, data_bitrate=data_bitrate
                )
            else:
                transport = CANTransport(interface_name, bitrate=bitrate)

        self.device: HandDevice = HandDevice(
            model="O30",
            side=side,
            transport=transport,
            config=DeviceConfig(
                hop_transport=TransportKind.CAN_FD if can_fd else TransportKind.CAN
            ),
            protocol_backend=O30ProtocolBackend(
                HandSide(side), request_id=request_id, can_fd=can_fd
            ),
        )

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.device.joint_names

    def open(self) -> O30:
        self.device.open()
        return self

    def close(self) -> None:
        self.device.close()

    def __enter__(self) -> O30:  # noqa: PYI034 (Python 3.10)
        return self.open()

    def __exit__(self, *_exc: object) -> None:
        self.close()
