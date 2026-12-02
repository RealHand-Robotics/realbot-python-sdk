"""Read a hand over SLCAN, classic MacCAN/PCAN, or a gs_usb CAN FD adapter."""

import argparse
import json
import sys


def probe(model, side, port, classic_o30, backend, libusb_path=None):
    from realhand import L6, L20, O6, O30

    if model == "O30":
        if backend == "gsusb":
            from realhand.hand.o30.macos import macos_canfd_transport

            transport = macos_canfd_transport(serial=port, libusb_path=libusb_path)
            config = None
        elif classic_o30:
            from linkerbot_hand import DeviceConfig, TransportKind
            from linkerbot_transport.can import CANTransport

            transport = CANTransport(port, backend, bitrate=1_000_000)
            config = DeviceConfig(hop_transport=TransportKind.CAN)
        else:
            from linkerbot_transport.canfd import PythonCANFDTransport

            transport = PythonCANFDTransport(
                port, "slcan", bitrate=1_000_000, data_bitrate=5_000_000
            )
            config = None
        with O30(side=side, transport=transport, config=config) as hand:
            identity = hand.get_device_info(timeout=2)
            sample = hand.get_angles(timeout=2)
            return {
                "reported_model": identity.model,
                "reported_side": identity.side.value,
                "serial": identity.serial_number,
                "angles_percent": dict(
                    zip(hand.joint_names(), sample.percent, strict=True)
                ),
            }

    models = {"L6": L6, "O6": O6, "L20": L20}
    with models[model](side=side, interface_type=backend, interface_name=port) as hand:
        hand.stop_polling()
        sample = hand.angle.get_blocking(timeout_ms=2000)
        values = sample.angles.to_list()
        result = {
            "selected_model": model,
            "selected_side": side,
            "angles_percent": values,
        }
        try:
            identity = hand.version.get_device_info()
        except TimeoutError as error:
            # Classic models use a fixed, shorter timeout for identity queries.
            result["identity_error"] = str(error)
        else:
            result["serial"] = identity.serial_number
            result["firmware"] = str(identity.firmware_version)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    ports = actions.add_parser(
        "ports", help="list available channels without opening them"
    )
    ports.add_argument("--backend", choices=["slcan", "pcan"], default="slcan")
    read = actions.add_parser(
        "read", help="query current angles and device information"
    )
    read.add_argument("--model", choices=["L6", "O6", "L20", "O30"], required=True)
    read.add_argument("--side", choices=["left", "right"], required=True)
    read.add_argument(
        "--backend",
        choices=["slcan", "pcan", "gsusb"],
        default="slcan",
        help="SLCAN, classic PCAN via MacCAN, or the O30 gs_usb CAN FD adapter",
    )
    read.add_argument(
        "--port",
        required=True,
        help="SLCAN device, PCAN channel, or the USB adapter serial for gsusb",
    )
    read.add_argument("--libusb-path", help="optional libusb dylib path for gsusb")
    read.add_argument(
        "--classic-o30",
        action="store_true",
        help="use only when the O30 is already configured for classic CAN",
    )
    args = parser.parse_args()
    try:
        if args.action == "ports" and args.backend == "pcan":
            import can
            from can.interfaces.pcan.basic import PCANBasic

            # python-can returns an empty discovery result when the library is missing.
            PCANBasic()
            result = [
                {"channel": item["channel"], "supports_fd": item.get("supports_fd")}
                for item in can.detect_available_configs(interfaces="pcan")
            ]
        elif args.action == "ports":
            from serial.tools.list_ports import comports

            result = [
                {
                    "port": item.device,
                    "description": item.description,
                    "usb_id": item.hwid,
                }
                for item in sorted(comports())
            ]
        else:
            if args.backend == "gsusb" and (args.model != "O30" or args.classic_o30):
                parser.error("the gsusb profile requires an O30 configured for CAN FD")
            if args.libusb_path and args.backend != "gsusb":
                parser.error("--libusb-path applies to the gsusb backend only")
            if args.classic_o30 and args.model != "O30":
                parser.error("--classic-o30 applies to O30 only")
            if args.backend == "pcan" and args.model == "O30" and not args.classic_o30:
                parser.error(
                    "the classic PCAN-USB profile requires the O30 to be in classic CAN mode; then use --classic-o30"
                )
            result = probe(
                args.model,
                args.side,
                args.port,
                args.classic_o30,
                args.backend,
                args.libusb_path,
            )
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if isinstance(result, dict) and "identity_error" in result else 0


if __name__ == "__main__":
    sys.exit(main())
