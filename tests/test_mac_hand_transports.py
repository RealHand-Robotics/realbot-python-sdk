"""Exercise the SDK through python-can, pyserial and an actual macOS pseudo-TTY.

The peer emulates the serial side of a SLCAN adapter and its attached hand.
It never enumerates or opens any hardware. Run with the O30 extra installed
to include the CANable-style CAN FD case.
"""

import os
import select
import sys
import threading
from contextlib import contextmanager

import pytest

from realhand import L6, L20, O6, O30
from tests.test_o30_offline import MEASURED_V25, TARGET_FRAME, identity_bytes

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS PTY validation")

FD_SIZES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64)


@contextmanager
def serial_adapter(reply):
    """Serve CR-terminated SLCAN lines from the master end of a new PTY."""
    import pty
    import tty

    pytest.importorskip("serial")
    master, slave = pty.openpty()
    tty.setraw(slave)
    lines = []
    errors = []
    stopped = threading.Event()

    def run():
        pending = b""
        try:
            while not stopped.is_set():
                if not select.select([master], [], [], 0.05)[0]:
                    continue
                pending += os.read(master, 4096)
                while b"\r" in pending:
                    data, pending = pending.split(b"\r", 1)
                    line = data.decode("ascii")
                    lines.append(line)
                    if line.startswith(("t", "d")):
                        response = reply(line)
                        if response is not None:
                            os.write(master, response.encode("ascii") + b"\r")
        except Exception as error:
            errors.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        yield os.ttyname(slave), lines
    finally:
        stopped.set()
        worker.join(timeout=1)
        os.close(slave)
        os.close(master)
        if errors:
            raise errors[0]


# Frame map from the L20 device layout, with unused slots at zero.
L20_SLOTS = (
    (0, 1, 2, None, None, 3),
    (4, None, 5, None, None, 6),
    (7, None, 8, None, None, 9),
    (10, None, 11, None, None, 12),
    (13, None, 14, None, None, 15),
)


@pytest.mark.parametrize(
    ("model", "side", "can_id"),
    [(L6, "left", 0x28), (O6, "right", 0x27), (L20, "right", 0x27)],
)
def test_mac_classic_slcan_roundtrip(model, side, can_id):
    if model is L20:
        slots = {0x41 + i: joint_slots for i, joint_slots in enumerate(L20_SLOTS)}
    else:
        slots = {0x01: range(6)}
    count = 16 if model is L20 else 6
    measured = list(range(20, 20 + count))
    targets = list(range(50, 50 + count))
    target_bytes = [round(percent * 255 / 100) for percent in targets]
    observed_targets = {}
    received = threading.Event()

    def slots_for(values, command):
        return bytes(0 if index is None else values[index] for index in slots[command])

    def reply(line):
        assert line[0] == "t" and int(line[1:4], 16) == can_id
        data = bytes.fromhex(line[5:])
        assert len(data) == int(line[4])
        command = data[0]
        if command not in slots:
            return None  # The SDK also polls optional sensors on startup.
        if len(data) > 1:
            observed_targets[command] = data[1:]
            if len(observed_targets) == len(slots):
                received.set()
        feedback = bytes([command]) + slots_for(measured, command)
        return f"t{can_id:03X}{len(feedback)}{feedback.hex()}"

    with serial_adapter(reply) as (port, lines):
        with model(side=side, interface_name=port, interface_type="slcan") as hand:
            hand.stop_polling()
            sample = hand.angle.get_blocking(timeout_ms=1500)
            assert sample.angles.to_list() == pytest.approx(
                [v * 100 / 255 for v in measured]
            )
            assert observed_targets == {}
            hand.angle.set_angles(targets)
            assert received.wait(1)
            assert observed_targets == {
                cmd: slots_for(target_bytes, cmd) for cmd in slots
            }
        assert "S8" in lines  # 1 Mbit/s nominal
        assert hand.is_closed()


def test_mac_o30_slcan_fd_roundtrip():
    pytest.importorskip("linkerbot_hand")
    from linkerbot_hand import CommandStage
    from linkerbot_transport.canfd import PythonCANFDTransport

    identity = identity_bytes("O30", "right")
    written = []

    def reply(line):
        assert line[0] == "d" and int(line[1:4], 16) == 0x001
        data = bytes.fromhex(line[5:])
        assert len(data) == FD_SIZES[int(line[4], 16)]
        control, start, length = data[:3]
        if len(data) > 3:
            written.append(data[: 3 + length])
        if control == 0x41:
            value = identity
        elif control == 0x01:
            value = MEASURED_V25
        else:
            assert control in (0x0C, 0x89, 0x8A, 0x8B)
            value = bytes(25)
        response = data[:3] + value[start : start + length]
        dlc = next(i for i, size in enumerate(FD_SIZES) if size >= len(response))
        return f"d401{dlc:X}" + response.ljust(FD_SIZES[dlc], b"\0").hex()

    with serial_adapter(reply) as (port, lines):
        transport = PythonCANFDTransport(
            port, "slcan", bitrate=1_000_000, data_bitrate=5_000_000
        )
        with O30(side="right", transport=transport) as hand:
            assert hand.get_device_info(timeout=1).serial_number == "SIM-O30-001"
            assert hand.get_angles(timeout=1).raw == tuple(range(0x10, 0x24))
            assert written == []
            assert (
                hand.set_angles(range(0x40, 0x54)).wait(timeout=1)
                is CommandStage.ACKNOWLEDGED
            )
            assert written == [TARGET_FRAME]
        assert (
            "S8" in lines and "Y5" in lines
        )  # classic arbitration and 5 Mbit/s data timing
        assert hand.is_closed()
