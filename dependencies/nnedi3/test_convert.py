import importlib.util
import struct
from pathlib import Path

import pytest

CONVERTER_PATH = Path(__file__).parent / "convert.py"
CONVERTER_SPEC = importlib.util.spec_from_file_location("nnedi3_convert", CONVERTER_PATH)
convert = importlib.util.module_from_spec(CONVERTER_SPEC)
CONVERTER_SPEC.loader.exec_module(convert)


def valid_weights_bytes() -> bytes:
    pattern = struct.pack("<4f", 0.0, 1.0, -2.5, 0.25)
    repeats = convert.EXPECTED_FLOATS // 4
    return pattern * repeats


def test_valid_weights_pass_through_unchanged(tmp_path):
    source = tmp_path / "nnedi3_weights.bin"
    target = tmp_path / "out.bin"
    content = valid_weights_bytes()
    source.write_bytes(content)

    convert.convert_weights(source, target)

    assert target.read_bytes() == content


def test_truncated_weights_are_refused(tmp_path):
    source = tmp_path / "nnedi3_weights.bin"
    target = tmp_path / "out.bin"
    source.write_bytes(valid_weights_bytes()[:-4])

    with pytest.raises(convert.ConvertError, match="expected 13574928"):
        convert.convert_weights(source, target)

    assert not target.exists()


def test_oversized_weights_are_refused(tmp_path):
    source = tmp_path / "nnedi3_weights.bin"
    target = tmp_path / "out.bin"
    source.write_bytes(valid_weights_bytes() + b"\x00\x00\x00\x00")

    with pytest.raises(convert.ConvertError, match="expected 13574928"):
        convert.convert_weights(source, target)

    assert not target.exists()


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_weights_are_refused(tmp_path, bad_value):
    source = tmp_path / "nnedi3_weights.bin"
    target = tmp_path / "out.bin"
    content = bytearray(valid_weights_bytes())
    bad_index = 12345
    struct.pack_into("<f", content, bad_index * 4, bad_value)
    source.write_bytes(bytes(content))

    with pytest.raises(convert.ConvertError, match=f"index {bad_index}"):
        convert.convert_weights(source, target)

    assert not target.exists()


def test_main_converts_weights_file(tmp_path):
    sources = tmp_path / "sources"
    output = tmp_path / "output"
    sources.mkdir()
    output.mkdir()
    content = valid_weights_bytes()
    (sources / convert.FILE_NAME).write_bytes(content)

    status = convert.main([str(sources), str(output)])

    written = sorted(path.name for path in output.iterdir())
    assert status == 0
    assert written == [convert.FILE_NAME]
    assert (output / convert.FILE_NAME).read_bytes() == content
