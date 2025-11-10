import numpy as np
from core.io_utils import load_raw_image
from core.quantization import quantize_midtread_mid
from core.entropy import entropy, huffman_rate
from core.distortion import psnr, pae, spectral_angle
from visualization.plots import plot_rate_distortion

def compute_rate_distortion(image_path, width, height, channels, sample_size,
                            quant_steps=None, label="Quantizer + Huffman"):
    if quant_steps is None:
        quant_steps = [1, 5, 10, 20, 50, 100, 200, 500, 1000]

    data = load_raw_image(image_path, width, height, channels, sample_size)
    orig_entropy = entropy(data)
    print(f"Original entropy: {orig_entropy:.3f} bits/sample")

    bitrates, psnrs, paes, sams = [], [], [], []

    for step in quant_steps:
        q = quantize_midtread_mid(data, step)
        rate = huffman_rate(q)
        psnr_val = psnr(data, q)
        pae_val = pae(data, q)
        sam_val = spectral_angle(data, q, axis=0)
        bitrates.append(rate)
        psnrs.append(psnr_val)
        paes.append(pae_val)
        sams.append(sam_val)
        print(f"Δ={step:<4} | rate={rate:.3f} bits/s | PSNR={psnr_val:.2f} dB | PAE={pae_val:.1f} | SAM={sam_val:.2f}°")

    plot_rate_distortion(bitrates, psnrs, label=label)
    return {'bitrates': np.array(bitrates), 'psnr': np.array(psnrs), 'pae': np.array(paes), 'sam': np.array(sams)}
