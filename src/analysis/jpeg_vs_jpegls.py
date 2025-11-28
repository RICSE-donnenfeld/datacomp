import numpy as np
import os
import imagecodecs
import matplotlib.pyplot as plt
from coders.jpeg_thorfdbg import ThorfdbgJPEG
from core.io_utils import load_raw_image
from core.quantization import Quantizer
from core.distortion import psnr, pae
from core.entropy import huffman_rate


def comp(image_path, width, height, channels, sample_size,
         band=0, jpeg_qualities=None, jls_nears=None):
    """
    Compare JPEG and JPEG-LS (imagecodecs) on PSNR & PAE
    """
    if jpeg_qualities is None:
        jpeg_qualities = np.linspace(0, 100, 20, dtype=int)
    if jls_nears is None:
        jls_nears = [0, 1, 2, 3, 5, 10]

    data = load_raw_image(image_path, width, height, channels, sample_size).astype(np.uint8)
    H, W = data.shape[-2], data.shape[-1]
    if data.ndim == 3:
        rgb = np.transpose(data[:3], (1, 2, 0))  # (H, W, 3)
    else:
        rgb = data
    rgb = np.ascontiguousarray(rgb.astype(np.float32))  # ensure float comparison

    # helper to normalise possible decoder scaling mismatches
    def normalize_decoded(dec):
        dec = np.asarray(dec, dtype=np.float32)
        # if decoder returned 0–1 floats, rescale to 0–255
        if dec.max() <= 1.0:
            dec *= 255.0
        return np.clip(dec, 0, 255)

    # ---------- JPEG ----------
    j_rates, j_psnr, j_pae = [], [], []
    for qf in jpeg_qualities:
        enc = imagecodecs.jpeg_encode(rgb.astype(np.uint8), level=qf)
        dec = normalize_decoded(imagecodecs.jpeg_decode(enc))
        bits = 8.0 * len(enc) / (H * W * 3)
        j_rates.append(bits)
        j_psnr.append(psnr(rgb, dec))
        j_pae.append(pae(rgb, dec))
        print(f"[JPEG] Q={qf:<3}  {bits:.3f} bpp  PSNR={j_psnr[-1]:.2f} dB  PAE={j_pae[-1]:.1f}")

    # ---------- JPEG-LS ----------
    jls_rates, jls_psnr, jls_pae = [], [], []
    for near in jls_nears:
        enc = imagecodecs.jpegls_encode(rgb.astype(np.uint8), near)
        dec = normalize_decoded(imagecodecs.jpegls_decode(enc))
        bits = 8.0 * len(enc) / (H * W * 3)
        jls_rates.append(bits)
        jls_psnr.append(psnr(rgb, dec))
        jls_pae.append(pae(rgb, dec))
        print(f"[JPEGLS] near={near:<2}  {bits:.3f} bpp  PSNR={jls_psnr[-1]:.2f} dB  PAE={jls_pae[-1]:.1f}")

    # ---------- plots ----------
    plt.figure(figsize=(8, 5))
    plt.plot(j_rates, j_psnr, "o-", label="JPEG")
    plt.plot(jls_rates, jls_psnr, "s-", label="JPEG-LS")
    plt.title("Rate–Distortion (PSNR)")
    plt.xlabel("Rate [bpp]")
    plt.ylabel("PSNR [dB]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("rd_psnr.png", dpi=150)

    plt.figure(figsize=(8, 5))
    plt.plot(j_rates, j_pae, "o-", label="JPEG")
    plt.plot(jls_rates, jls_pae, "s-", label="JPEG-LS")
    plt.title("Rate–Distortion (PAE)")
    plt.xlabel("Rate [bpp]")
    plt.ylabel("Peak Absolute Error [intensity units]")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("rd_pae.png", dpi=150)

    return {
        "jpeg": dict(rate=j_rates, psnr=j_psnr, pae=j_pae),
        "jpegls": dict(rate=jls_rates, psnr=jls_psnr, pae=jls_pae),
    }

