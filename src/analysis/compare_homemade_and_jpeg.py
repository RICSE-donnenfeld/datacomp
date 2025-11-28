import numpy as np
import imagecodecs
from coders.jpeg_thorfdbg import ThorfdbgJPEG
from core.io_utils import load_raw_image
from core.quantization import Quantizer
from core.distortion import psnr
from core.entropy import huffman_rate
from visualization.plots import plot_rd_curves

"""
Compares HuffmanQuant, JPEG(imagecodec), JPEGLS(imagecodec), JPEG(thor)
"""
def ec_comparison(image_path, width, height, channels, sample_size,
                        band=0, quant_steps=None, jpeg_qualities=None, jls_nears=None):
    """
    Run rate–distortion comparison on one image band.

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

    data = load_raw_image(image_path, width, height, channels, sample_size).astype(int)
    band_data = data[band] if data.ndim == 3 else data
    H, W = band_data.shape[-2], band_data.shape[-1]

    curves = []

    q = Quantizer(step=1)
    q_rates, q_psnr = [], []
    for s in quant_steps:
        q.step = s
        idx = q.quantize(band_data)
        rec = q.dequantize(idx)
        q_rates.append(huffman_rate(idx))
        q_psnr.append(psnr(band_data, rec))
        print(f"[Q+H] Δ={s:<4} → {q_rates[-1]:.3f} bpp, PSNR={q_psnr[-1]:.2f} dB")
    curves.append((np.array(q_rates), np.array(q_psnr), "Quant+Huff"))

    j_rates, j_psnr = [], []
    for qf in jpeg_qualities:
        enc = imagecodecs.jpeg_encode(band_data.astype(np.uint8), level=qf)
        dec = imagecodecs.jpeg_decode(enc).astype(float)
        bits = 8.0 * len(enc) / (H * W)
        j_rates.append(bits)
        j_psnr.append(psnr(band_data, dec))
        print(f"[JPEG] quality={qf:<3} → {bits:.3f} bpp, PSNR={j_psnr[-1]:.2f} dB")
    curves.append((np.array(j_rates), np.array(j_psnr), "JPEG (imagecodecs)"))

    jls_rates, jls_psnr = [], []
    for near in jls_nears:
        enc = imagecodecs.jpegls_encode(band_data.astype(np.uint16))
        dec = imagecodecs.jpegls_decode(enc).astype(float)
        bits = 8.0 * len(enc) / (H * W)
        jls_rates.append(bits)
        jls_psnr.append(psnr(band_data, dec))
        mode = "lossless" if near == 0 else f"near={near}"
        print(f"[JPEG-LS] {mode:<9} → {bits:.3f} bpp, PSNR={jls_psnr[-1]:.2f} dB")
    curves.append((np.array(jls_rates), np.array(jls_psnr), "JPEG-LS (imagecodecs)"))

    codec = ThorfdbgJPEG()
    t_rates, t_psnrs = [], []
    for q in jpeg_qualities:
        rec, nbytes = codec.compress_decompress_band(band_data, quality=q)
        bits = 8 * nbytes / (H * W)
        t_rates.append(bits)
        t_psnrs.append(psnr(band_data, rec))
        print(f"[JPEG Thor] quality={q:<3} → {bits:.3f} bpp, PSNR={t_psnrs[-1]:.2f} dB")
    curves.append((np.array(t_rates), np.array(t_psnrs), "JPEG-LS (ThorfdbgJPEG)"))


    plot_rd_curves(curves, title=f"RD comparison (band {band})")
    return curves

