import numpy as np
from core.io_utils import load_raw_image
from core.quantization import Quantizer
from core.entropy import entropy, huffman_rate
from core.distortion import psnr, pae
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
        quantizer = Quantizer(step)
        q = quantizer.quantize(data)
        rate = huffman_rate(q)
        psnr_val = psnr(data, q)
        pae_val = pae(data, q)
        bitrates.append(rate)
        psnrs.append(psnr_val)
        paes.append(pae_val)
        print(f"Δ={step:<4} | rate={rate:.3f} bits/s | PSNR={psnr_val:.2f} dB | PAE={pae_val:.1f} ")

    plot_rate_distortion(bitrates, psnrs, label)
    return {'bitrates': np.array(bitrates), 'psnr': np.array(psnrs), 'pae': np.array(paes)}
