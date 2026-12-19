# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Validates and copies NNEDI3's binary weights file."""

import math
import struct
import sys
from pathlib import Path

EXPECTED_BYTES = 13_574_928
EXPECTED_FLOATS = EXPECTED_BYTES // 4
FILE_NAME = "nnedi3_weights.bin"


class ConvertError(Exception):
    pass


def convert_weights(source: Path, target: Path) -> None:
    data = source.read_bytes()

    if len(data) != EXPECTED_BYTES:
        raise ConvertError(f"{source.name}: is {len(data)} bytes, expected {EXPECTED_BYTES}")

    values = struct.unpack(f"<{EXPECTED_FLOATS}f", data)
    for index, value in enumerate(values):
        if not math.isfinite(value):
            raise ConvertError(f"{source.name}: float at index {index} is not finite ({value})")

    target.write_bytes(data)


def main(arguments: list[str]) -> int:
    sources = Path(arguments[0])
    output = Path(arguments[1])

    source = sources / FILE_NAME
    target = output / FILE_NAME
    convert_weights(source, target)

    return 0


if __name__ == "__main__":
    try:
        status = main(sys.argv[1:])
    except ConvertError as error:
        print(f"error: {error}", file=sys.stderr)
        status = 1

    sys.exit(status)
