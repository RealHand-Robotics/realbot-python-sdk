"""Exercise Realbot's O30 entry point with real HOP encoding on a memory bus."""

from importlib.util import find_spec

import pytest

from realhand import O30, ValidationError

# V25 contains five reserved wire slots. Keep these golden packets independent
# of the encoder under test so a change in joint ordering is observable.
MEASURED_V25 = bytes.fromhex(
    "10 00 00 00 00 11 12 13 14 15 16 17 18 19 1a 00 1b 1c 1d 1e 1f 20 21 22 23"
)
TARGET_FRAME = bytes.fromhex(
    "01 00 19 40 00 00 00 00 41 42 43 44 45 46 47 48 49 4a 00 4b 4c 4d 4e 4f 50 51 52 53"
)


def identity_bytes(model, side):
    """Minimal synthetic MI 0x41 identity, deployed 225-byte layout."""
    data = bytearray(225)
    fields = {
        0x00: model,
        0x39: "SIM-O30-001",
        0x59: "HOP",
        0x61: "0.0.4",
        0x69: "V1.2.0",
        0x71: "V1.1.0",
        0x89: "1.2.2",
        0xD9: side.upper(),
    }
    for offset, value in fields.items():
        data[offset : offset + len(value)] = value.encode("ascii")
    return bytes(data)


@pytest.fixture
def memory_bus():
    if find_spec("linkerbot_hand") is None:
        pytest.skip("install the O30 extra to run CAN-FD protocol tests")

    import can
    from linkerbot_transport import CANRouteKey
    from linkerbot_transport.canfd import CANFDMessage
    from linkerbot_transport.testing import FakeTransport

    class MemoryBus(FakeTransport):
        def __init__(self, side="right", model="O30", *, classic=False):
            super().__init__(
                route_key_of=lambda msg: CANRouteKey(
                    msg.arbitration_id, msg.is_extended_id
                )
            )
            self.request_id = {"right": 0x001, "left": 0x002}[side]
            self.identity = identity_bytes(model, side)
            self.classic = classic

        def send(self, msg):
            receipt = super().send(msg)
            assert msg.arbitration_id == self.request_id
            assert not msg.is_extended_id
            if self.classic:
                assert isinstance(msg, can.Message) and not msg.is_fd
                assert len(msg.data) <= 8
            else:
                assert isinstance(msg, CANFDMessage) and msg.frame_type == 0x04
            control, start, length = msg.data[:3]
            if control == 0x41:
                value = self.identity
            elif control == 0x01:
                # Measured angle feedback can lag behind the commanded target.
                value = MEASURED_V25
            else:
                # Faults, stall times, thresholds and hold currents at startup.
                assert control in (0x0C, 0x89, 0x8A, 0x8B)
                value = bytes(25)
            payload = value[start : start + length]
            assert len(payload) == length
            data = bytes((control, start, length)) + payload
            response_id = self.request_id | 0x400
            if self.classic:
                reply = can.Message(
                    arbitration_id=response_id,
                    data=data,
                    is_extended_id=False,
                    check=True,
                )
            else:
                reply = CANFDMessage(
                    arbitration_id=response_id,
                    data=data,
                    is_extended_id=False,
                    frame_type=0x04,
                )
            self.emit(reply)
            return receipt

    return MemoryBus


def test_constructor_requires_exactly_one_bus():
    with pytest.raises(ValidationError):
        O30(side="right")
    with pytest.raises(ValidationError):
        O30(side="right", interface_name="can0", transport=object())


@pytest.mark.parametrize("side", ["left", "right"])
def test_read_identity_and_angles_without_motion(memory_bus, side):
    bus = memory_bus(side)
    with O30(side=side, transport=bus) as hand:
        info = hand.get_device_info(timeout=1)
        assert (info.model, info.side.value, info.serial_number) == (
            "O30",
            side,
            "SIM-O30-001",
        )
        names = hand.joint_names()
        assert len(set(names)) == 20
        assert (names[0], names[-1]) == ("thumb_rotation", "pinky_tip")

        sent_before_read = len(bus.sent)
        assert hand.get_angles(timeout=1).raw == tuple(range(0x10, 0x24))
        assert [msg.data for msg in bus.sent[sent_before_read:]] == [b"\x01\x00\x19"]
    hand.close()
    assert hand.is_closed()
    assert all(len(msg.data) == 3 for msg in bus.sent)
    assert not bus.get_health().connected


def test_commands_use_v25_order_and_return_measured_feedback(memory_bus):
    from linkerbot_hand import CommandStage, DataOrigin
    from linkerbot_hand import ValidationError as VendorValidationError

    bus = memory_bus()
    with O30(side="right", transport=bus) as hand:
        with pytest.raises(VendorValidationError):
            hand.set_angles([0] * 19)
        with pytest.raises(VendorValidationError):
            hand.set_percent_angles([101] * 20)
        assert all(len(msg.data) == 3 for msg in bus.sent)

        handle = hand.set_angles(range(0x40, 0x54))
        assert handle.wait(timeout=1) is CommandStage.ACKNOWLEDGED
        assert bus.sent[-1].data == TARGET_FRAME
        sample = hand.get_snapshot().angles
        assert sample.meta.origin is DataOrigin.DEVICE_COMMAND_FEEDBACK
        assert sample.raw == tuple(range(0x10, 0x24))

        handle = hand.set_percent_angles([0] * 20)
        assert handle.wait(timeout=1) is CommandStage.ACKNOWLEDGED
        # The first six joints use 0 at 0%; the fourteen flexion joints use 255.
        assert bus.sent[-1].data == (
            b"\x01\x00\x19" + bytes(10) + b"\xff" * 5 + b"\x00" + b"\xff" * 9
        )


def test_wrong_product_fails_before_motion_and_releases_bus(memory_bus):
    from linkerbot_hand import IdentityMismatchError

    bus = memory_bus(model="L30")
    with pytest.raises(IdentityMismatchError):
        O30(side="right", transport=bus)
    assert [msg.data for msg in bus.sent] == [b"\x41\x00\x10"]
    assert not bus.get_health().connected


@pytest.mark.parametrize("classic", [False, True])
def test_named_interface_selects_requested_transport(memory_bus, monkeypatch, classic):
    import linkerbot_transport.can
    import linkerbot_transport.canfd
    from linkerbot_hand import DeviceConfig, TransportKind

    bus = memory_bus(classic=classic)

    def open_simulated_interface(name):
        assert name == "sim0"
        return bus

    # Patch both OS-facing constructors so an incorrect selection cannot open hardware.
    def unexpected_transport(name):
        pytest.fail(f"wrong transport selected for {name!r}")

    monkeypatch.setattr(
        linkerbot_transport.can,
        "CANTransport",
        open_simulated_interface if classic else unexpected_transport,
    )
    monkeypatch.setattr(
        linkerbot_transport.canfd,
        "SocketCANFDTransport",
        unexpected_transport if classic else open_simulated_interface,
    )
    config = DeviceConfig(hop_transport=TransportKind.CAN) if classic else None
    with O30(side="right", interface_name="sim0", config=config) as hand:
        start = len(bus.sent)
        assert hand.get_angles(timeout=1).raw == tuple(range(0x10, 0x24))
        expected = (
            [bytes((1, offset, 5)) for offset in range(0, 25, 5)]
            if classic
            else [b"\x01\x00\x19"]
        )
        assert [bytes(msg.data) for msg in bus.sent[start:]] == expected
