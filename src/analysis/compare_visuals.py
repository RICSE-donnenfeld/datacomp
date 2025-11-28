import numpy as np
import imagecodecs
from core.io_utils import RawImage
from core.quantization import Quantizer
from core.distortion import psnr
from core.entropy import huffman_rate
from visualization.plots import plot_rd_curves

"""
Compares HuffmanQuant, JPEG(imagecodec), JPEGLS(imagecodec), JPEG(thor)
"""
def visual_comparison(image_path, width, height, channels, sample_size,
                        band=0, quant_steps=None, jpeg_qualities=None, jls_nears=None):
    """
    Run rate–distortion comparison on 3 bands image.

    Args:
        image_path: path to RAW file
        width, height, channels, sample_size: geometry / bit-depth
        band: band index for comparison
        quant_steps: list of quantization steps Δ
        jpeg_qualities: list of JPEG quality factors (0–100)
        jls_nears: list of JPEG-LS near-lossless tolerances
    """

    #defaults
    if quant_steps is None:
        quant_steps = [1, 2, 5, 10, 20, 50, 100, 200]
    if jpeg_qualities is None:
        jpeg_qualities = [100, 95, 85, 75, 65, 50, 35, 25, 15, 10]
    if jls_nears is None:
        jls_nears = [0, 1, 2, 3, 5, 10]

    img = RawImage(image_path, width, height, channels, sample_size)
    data = img.data.astype(int)
    band_data = data[band] if data.ndim == 3 else data
    H, W = band_data.shape[-2], band_data.shape[-1]
    rgb = np.transpose(data[:3], (1, 2, 0)) # (H, W, 3)
    rgb = np.ascontiguousarray(rgb.astype(np.uint8))

    curves = []

    q = Quantizer(step=1)
    q_rates, q_psnr = [], []
    for s in quant_steps:
        q.step = s
        idx = q.quantize(data.flatten())
        rec = q.dequantize(idx)
        q_rates.append(huffman_rate(idx))
        q_psnr.append(psnr(data.flatten(), rec))
        print(f"[Q+H] Δ={s:<4} → {q_rates[-1]:.3f} bpp, PSNR={q_psnr[-1]:.2f} dB")
    curves.append((np.array(q_rates), np.array(q_psnr), "Quant+Huff"))

    j_rates, j_psnr = [], []
    for qf in jpeg_qualities:
        enc = imagecodecs.jpeg_encode(rgb, level=qf)
        dec = imagecodecs.jpeg_decode(enc).astype(float)
        bits = 8.0 * len(enc) / (H * W * 3)
        j_rates.append(bits)
        j_psnr.append(psnr(rgb, dec))
        print(f"[JPEG] quality={qf:<3} → {bits:.3f} bpp, PSNR={j_psnr[-1]:.2f} dB")
    curves.append((np.array(j_rates), np.array(j_psnr), "JPEG (imagecodecs)"))

    jls_rates, jls_psnr = [], []
    enc = imagecodecs.jpegls_encode(rgb)
    dec = imagecodecs.jpegls_decode(enc).astype(float)
    bits = 8.0 * len(enc) / (H * W * 3)
    jls_rates.append(bits)
    jls_psnr.append(psnr(rgb, dec))
    print(f"[JPEG-LS] → {bits:.3f} bpp, PSNR={jls_psnr[-1]:.2f} dB")
    curves.append((np.array(jls_rates), np.array(jls_psnr), "JPEG-LS (imagecodecs)"))

    plot_rd_curves(curves, title=f"RD comparison 3 Bands")
    return curves

