import numpy as np
import matplotlib.pyplot as plt
from core.quantization import Quantizer

def show_quantization_histograms(step=5.0, samples=5000):
    """
    Generate random data and show how quantization and dequantization affect value distributions.
    """
    # Gaussian distribution for realism
    x = np.random.normal(loc=0, scale=20, size=samples)

    q = Quantizer(step=step)
    indices = q.quantize(x)
    x_hat = q.dequantize(indices)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    bins = np.arange(np.min(x_hat) - step, np.max(x_hat) + step, step)

    axes[0].hist(x, bins=50, color="C0", alpha=0.7)
    axes[0].set_title("Original values")

    axes[1].hist(indices, bins=np.arange(np.min(indices), np.max(indices)+1), color="C1", alpha=0.7)
    axes[1].set_title("Quantized indices")

    axes[2].hist(x_hat, bins=bins, color="C2", alpha=0.7)
    axes[2].set_title("Dequantized values")

    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Effect of quantization (Δ={step}) on value distribution", fontsize=13)
    plt.tight_layout()
    plt.savefig("quantization_hist.png", dpi=150)
    print("✅ Saved to quantization_hist.png")

if __name__ == "__main__":
    show_quantization_histograms(step=5.0)

