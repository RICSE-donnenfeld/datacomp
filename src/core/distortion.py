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

def rate_distortion_point(original, quantized, rate_fn, psnr_fn=psnr):
    return rate_fn(quantized), psnr_fn(original, quantized)
