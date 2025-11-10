import numpy as np

def mse(a, b):
    return np.mean((a - b) ** 2)

def psnr(a, b):
    err = mse(a, b)
    if err == 0:
        return float('inf')
    peak = np.max(a)
    return 10 * np.log10((peak ** 2) / err)

def pae(a, b):
    return np.max(np.abs(a - b))

def spectral_angle(a, b, axis=None):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    num = np.sum(a * b, axis=axis)
    denom = np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis)
    angle_rad = np.arccos(np.clip(num / np.maximum(denom, 1e-12), -1.0, 1.0))
    return np.degrees(np.mean(angle_rad))

def rate_distortion_point(original, quantized, rate_fn, psnr_fn=psnr):
    return rate_fn(quantized), psnr_fn(original, quantized)
