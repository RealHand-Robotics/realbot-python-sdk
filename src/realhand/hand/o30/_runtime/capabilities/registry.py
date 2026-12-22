"""Select the O30 HOP profile without opening the device."""

from dataclasses import replace

from ..api.enums import HandSide, ProtocolKind, TransportKind
from ..api.errors import ValidationError
from .models import o30_capabilities
from .types import DeviceCapabilities

SUPPORTED_MODELS = ("O30",)


def get_declared_capabilities(
    model: str,
    *,
    side: HandSide | str | None = None,
    protocol: ProtocolKind | str | None = None,
    transport_kind: TransportKind | str | None = None,
) -> DeviceCapabilities:
    if not isinstance(model, str) or model.casefold() != "o30":
        raise ValidationError(f"unsupported hand model {model!r}")
    if protocol not in (None, ProtocolKind.HOP):
        raise ValidationError("O30 requires the HOP protocol")
    try:
        resolved_side = HandSide(side.lower()) if isinstance(side, str) else side
    except ValueError as error:
        raise ValidationError("O30 side must be left or right") from error
    if resolved_side not in (HandSide.LEFT, HandSide.RIGHT):
        raise ValidationError("O30 side must be left or right")
    capabilities = o30_capabilities(resolved_side)
    if transport_kind in (None, TransportKind.CAN_FD):
        return capabilities
    if transport_kind != TransportKind.CAN:
        raise ValidationError("O30 requires CAN or CAN FD")
    return replace(
        capabilities,
        transport=replace(
            capabilities.transport,
            kind=TransportKind.CAN,
            data_bitrate=None,
            addressing_note=(
                "HOP configurable standard request ID; response=request|0x400. "
                "O30 defaults to right 1, left 2. Classic CAN, default 1 Mbit/s; "
                "at most five payload bytes per frame; BRS unavailable."
            ),
        ),
    )
