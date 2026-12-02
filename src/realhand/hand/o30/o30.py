"""O30 hand control through the Linkerbot HOP driver."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal

from realhand.exceptions import ValidationError

if TYPE_CHECKING:
    from linkerbot_hand import (
        AngleSample,
        CommandHandle,
        DeviceConfig,
        DeviceInfo,
        HandDevice,
        HandSnapshot,
    )


class O30:
    """Open and verify one O30 on an explicitly selected interface.

    Provide a Linux SocketCAN interface name or an existing Linkerbot transport.
    CAN FD is the default. Pass a vendor DeviceConfig for an alternate request
    ID or for classic CAN. Access additional capabilities through ``device``.
    """

    def __init__(
        self,
        side: Literal["left", "right"],
        interface_name: str | None = None,
        *,
        transport: object | None = None,
        config: DeviceConfig | None = None,
    ) -> None:
        if (interface_name is None) == (transport is None):
            raise ValidationError("provide exactly one of interface_name and transport")
        try:
            from linkerbot_hand import DeviceConfig, HandDevice, TransportKind
        except ModuleNotFoundError as error:
            if error.name not in {"linkerbot_hand", "linkerbot_transport"}:
                raise
            raise ImportError(
                "Install the Realbot SDK with the 'o30' extra."
            ) from error

        if config is not None and not isinstance(config, DeviceConfig):
            raise ValidationError("config must be a Linkerbot DeviceConfig")
        if interface_name is not None:
            if config is not None and config.hop_transport == TransportKind.CAN:
                from linkerbot_transport.can import CANTransport

                transport = CANTransport(interface_name)
            else:
                from linkerbot_transport.canfd import SocketCANFDTransport

                transport = SocketCANFDTransport(interface_name)

        self.device: HandDevice = HandDevice(
            model="O30", side=side, transport=transport, config=config
        )
        try:
            self.device.open()
        except BaseException:
            self.device.close()
            raise

    def joint_names(self) -> list[str]:
        """Return the public joint order shared by angle commands and feedback."""
        return [joint.name for joint in self.device.get_capabilities().joints]

    def get_angles(self, timeout: float = 1.0) -> AngleSample:
        """Read fresh joint feedback. The timeout is in seconds."""
        return self.device.get_angles(timeout=timeout)

    def set_angles(self, values: Iterable[int]) -> CommandHandle:
        """Submit 20 native angle targets (0–255) and return the command handle."""
        return self.device.set_angles(values)

    def set_percent_angles(self, values: Iterable[float]) -> CommandHandle:
        """Submit 20 percentage targets using the vendor's joint-specific mappings."""
        return self.device.set_percent_angles(values)

    def get_device_info(self, timeout: float = 1.0) -> DeviceInfo:
        """Read current device identity. The timeout is in seconds."""
        return self.device.get_device_info(timeout=timeout)

    def get_snapshot(self) -> HandSnapshot:
        """Return the latest cached samples without generating bus traffic."""
        return self.device.get_snapshot()

    def close(self) -> None:
        """Release the hand and its transport lease. Repeated calls are safe."""
        self.device.close()

    def is_closed(self) -> bool:
        """Return the current lifecycle state from the driver cache."""
        from linkerbot_hand import LifecycleState

        return self.device.get_health().lifecycle_state is LifecycleState.CLOSED

    def __enter__(self) -> O30:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
