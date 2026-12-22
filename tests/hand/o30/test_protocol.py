"""Hardware-free regression checks for the vendored O30 protocol."""

import pytest

from realhand import O30
from realhand.hand.o30 import PollingPlan, UnsupportedOperationError
from realhand.hand.o30._runtime.api import HandSide
from realhand.hand.o30._runtime.capabilities.registry import get_declared_capabilities
from realhand.hand.o30._runtime.capabilities.types import CommandSemantic
from realhand.hand.o30.codec import JOINT_SLOT_INDICES, decode_v25, encode_v25
from realhand.hand.o30.transactions import O30ProtocolBackend


def test_o30_installed_slots_are_preserved():
    vector = tuple(range(1, 21))
    encoded = encode_v25(vector)
    assert len(encoded) == 25 and decode_v25(encoded) == vector
    assert tuple(i for i, value in enumerate(encoded) if value) == JOINT_SLOT_INDICES


@pytest.mark.parametrize("can_fd", [False, True])
def test_realhand_o30_runtime_types_are_available_in_base_install(can_fd):
    hand = O30("right", can_fd=can_fd, transport=object())
    assert len(hand.joint_names) == 20
    assert PollingPlan(angles_hz=30).angles_hz == 30


def test_unverified_firmware_cannot_clear_fault_register():
    profile = get_declared_capabilities("O30", side="right")
    backend = O30ProtocolBackend(HandSide.RIGHT)
    with pytest.raises(UnsupportedOperationError, match="verified HOP 0.0.4"):
        backend.operation_transaction("clear_faults", profile)


def test_left_canfd_writes_to_the_left_endpoint():
    profile = get_declared_capabilities("O30", side="left")
    transaction = O30ProtocolBackend(HandSide.LEFT).command_transaction(
        CommandSemantic.ANGLES, tuple(range(20)), profile
    )
    (message,) = transaction.request_messages
    assert message.arbitration_id == 0x002
    assert not message.is_extended_id
    assert bytes(message.data[3:]) == encode_v25(tuple(range(20)))


def test_invalid_side_is_rejected_before_hardware_access():
    from realhand import ValidationError as RealhandValidationError

    with pytest.raises(RealhandValidationError, match="O30 side"):
        O30("unknown")
