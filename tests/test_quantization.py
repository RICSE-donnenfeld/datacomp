import numpy as np
from core.quantization import UniformQuantizer
from core.raw_data import RawImage

path_monkey = "../data/mandrill-u8be-3x512x512.raw"


def test_midtread_known_values():
    q = UniformQuantizer(step=20, midtread=True)
    monkey = RawImage.from_filename(path_monkey)

    def wrap(val):
        monkey.data = np.array([val], dtype=np.uint8)
        return monkey

    assert q.quantize(wrap(128))[0] == 0
    assert q.quantize(wrap(129))[0] == 0
    assert q.quantize(wrap(138))[0] == 1
    assert q.quantize(wrap(147))[0] == 1
    assert q.quantize(wrap(150))[0] == 1
    assert q.quantize(wrap(168))[0] == 2

    assert q.quantize(wrap(118))[0] == -1
    assert q.quantize(wrap(108))[0] == -1
    assert q.quantize(wrap(100))[0] == -1
    assert q.quantize(wrap(88))[0] == -2


def test_uniform_quantizer():
    q = UniformQuantizer(100, False)
    monkey = RawImage.from_filename(path_monkey)
    monkey.data = q.quantize(monkey)
    monkey.data = q.dequantize(monkey)
    monkey.write_ppm("test_out/monkey_q_dq_20.ppm")
