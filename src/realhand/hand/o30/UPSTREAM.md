# O30 protocol provenance

`codec.py`, `control.py`, `telemetry.py` and `transactions.py` were copied from
[Linkerbot Hand Python SDK 1.1.0](https://github.com/linker-bot/linkerbot-hand-python-sdk/tree/feb8664c6607dc9844c0d5f67cc2392c32d1ed67/src/linkerbot_hand/protocols/o30).
Imports were adapted to use the pinned upstream SDK for shared HOP framing,
identity, tactile decoding and runtime. See [LICENSE.upstream](LICENSE.upstream)
for the original MIT license and copyright notice.
