import matplotlib.pyplot as plt
from visualization.style import set_default_style

def plot_rate_distortion(bitrates, psnrs, label='Quantizer + Huffman'):
    set_default_style()
    plt.figure(figsize=(7,5))
    plt.plot(bitrates, psnrs, 'o-', label=label)
    plt.xlabel('Average bits per sample')
    plt.ylabel('PSNR (dB)')
    plt.title('Rate–Distortion Curve')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_entropy_reduction(results):
    set_default_style()
    steps, entropies, reductions = zip(*results)
    plt.figure(figsize=(7,5))
    plt.plot(steps, entropies, 'o-', label='Entropy after quantization')
    plt.xlabel('Quantization step Δ')
    plt.ylabel('Entropy (bits/sample)')
    plt.title('Entropy Reduction vs Quantization')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
