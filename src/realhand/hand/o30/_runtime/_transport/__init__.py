"""Physical transports and shared runtime primitives for the RealHand O30 SDK."""

from .contracts import (
    MessageTransport,
    TransportHealth,
    TransportLifecycle,
    TransportState,
)
from .errors import (
    ClosedError,
    DeviceFaultError,
    DeviceNotReadyError,
    DeviceStateError,
    ErrorCode,
    QueueFullError,
    TimeoutError,
    TransportBaseError,
    TransportError,
    UnsupportedOperationError,
    ValidationError,
    normalize_error,
)
from .pool import SharedTransportPool, TransportLease
from .receipts import BatchSendReceipt, SendOutcome, SendReceipt, SendResult
from .routing import (
    CANRouteKey,
    ReceiveRouter,
    ReceiveRouterHealth,
    RoutedMessage,
    RouteHealth,
    RouteSubscription,
)
from .transmit import (
    SendOptions,
    SendPolicy,
    TransmitArbiter,
    TransmitHealth,
    TransmitMode,
)

__all__ = [
    "BatchSendReceipt",
    "CANRouteKey",
    "ClosedError",
    "DeviceFaultError",
    "DeviceNotReadyError",
    "DeviceStateError",
    "ErrorCode",
    "MessageTransport",
    "QueueFullError",
    "ReceiveRouter",
    "ReceiveRouterHealth",
    "RouteHealth",
    "RouteSubscription",
    "RoutedMessage",
    "SendOptions",
    "SendOutcome",
    "SendPolicy",
    "SendReceipt",
    "SendResult",
    "SharedTransportPool",
    "TimeoutError",
    "TransmitArbiter",
    "TransmitHealth",
    "TransmitMode",
    "TransportBaseError",
    "TransportError",
    "TransportHealth",
    "TransportLease",
    "TransportLifecycle",
    "TransportState",
    "UnsupportedOperationError",
    "ValidationError",
    "normalize_error",
]
