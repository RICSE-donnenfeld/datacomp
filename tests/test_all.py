import numpy as np
from core.distortion import mse, psnr, pae, spectral_angle
from core.entropy import entropy, huffman_rate
from coders import arithmetic as ac, huffman as hf

def test_mse_psnr_identity():
    x = np.arange(100)
    assert mse(x, x) == 0
    assert np.isinf(psnr(x, x))

def test_pae():
    a = np.array([1, 2, 3])
    b = np.array([1, 5, 3])
    assert pae(a, b) == 3

def test_spectral_angle_zero():
    a = np.array([[1, 2, 3]])
    b = np.array([[1, 2, 3]])
    assert np.isclose(spectral_angle(a, b, axis=1), 0, atol=1e-6)

def test_entropy_and_huffman_rate():
    arr = np.array([0,0,0,1,1,2])
    H = entropy(arr)
    R = huffman_rate(arr)
    assert R >= H - 1e-9

def test_arithmetic_roundtrip():
    arr = np.array([0,1,0,2,1,0,0,1])
    code_tuple = ac.array_encode(arr)
    decoded = ac.array_decode(code_tuple)
    assert np.all(decoded == arr)
