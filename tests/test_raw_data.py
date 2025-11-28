from core.raw_data import RawImage
import pytest

path_moon = "../data/moon-u8be-3x2613x3900.raw"
path_monkey = "../data/mandrill-u8be-3x512x512.raw"
path_geo = "../data/Geo_Sample-u16be-242x1024x256.raw"
path_piano = "../data/piano-s16le-2channels.raw"


@pytest.mark.parametrize(
    "path,width,height,channels,bits,signed,endianness",
    [
        (path_moon, 2613, 3900, 3, 8, False, "be"),
        (path_monkey, 512, 512, 3, 8, False, "be"),
        (path_geo, 1024, 256, 242, 16, False, "be"),
    ],
)
def test_load_from_filename(path, width, height, channels, bits, signed, endianness):
    raw = RawImage.from_filename(path)
    assert raw.width == width
    assert raw.channels == channels
    assert raw.bits == bits
    assert raw.height == height
    assert raw.signed == signed
    assert raw.endianness == endianness

def test_write_ppm():
    monkey = RawImage.from_filename(path_monkey)
    monkey.write_ppm("test_out/monkey.ppm")

