import numpy as np
from core.io_utils import load_raw_image
from core.quantization import Quantizer
from core.entropy import entropy
from visualization.plots import plot_entropy_reduction

def entropy_and_quantization(image_path, width, height, channels, sample_size, steps):
    data = load_raw_image(image_path, width, height, channels, sample_size)
    orig_ent = entropy(data)
    results = []
    for s in steps:
        quantizer = Quantizer(s)
        q = quantizer.quantize(data)
        ent_q = entropy(q)
        red = (1 - ent_q / orig_ent) * 100
        results.append((s, ent_q, red))
        print(f"Δ={s:<4} → entropy={ent_q:.2f} bits/sample ({red:.1f}% ↓)")
    plot_entropy_reduction(results)
    return results
