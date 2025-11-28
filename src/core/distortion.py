import numpy as np

def mse(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    return np.mean((a - b) ** 2)

def psnr(a, b, max_val=None):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch after channel alignment: {a.shape} vs {b.shape}")

    err = np.mean((a - b) ** 2)
    if err == 0:
        return float("inf")

    if max_val is None:
        max_val = 255.0 if a.max() <= 255 else np.max(a)
    return 10 * np.log10((max_val ** 2) / err)

def pae(a, b):
    return np.max(np.abs(a - b))

def rate_distortion_point(original, quantized, rate_fn, psnr_fn=psnr):
    return rate_fn(quantized), psnr_fn(original, quantized)
