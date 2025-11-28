import matplotlib.pyplot as plt
import os
from visualization.style import set_default_style

def plot_rd_curves(curves, title="Rate–Distortion Comparison", out_dir="plots_out"):
    set_default_style()
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(8, 6))
    for bitrates, psnrs, label in curves:
        if len(bitrates) == 1: # si un seul point
            plt.scatter(bitrates, psnrs, s=100, marker="*", label=label, zorder=5)
        else:
            plt.plot(bitrates, psnrs, "o-", linewidth=1.8, markersize=5, label=label)

    plt.xlabel("Average bits per sample")
    plt.ylabel("PSNR (dB)")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(out_dir, "rd_curves.png")
    plt.savefig(out_path, dpi=150)
    print(f"✅ Saved RD plot to {out_path}")

    plt.close()

def plot_rate_distortion(bitrates, psnrs, label):
    set_default_style()
    plt.figure(figsize=(7,5))
    plt.plot(bitrates, psnrs, 'o-', label=label)
    plt.xlabel('Average bits per sample')
    plt.ylabel('PSNR (dB)')
    plt.title('Rate–Distortion Curve')
    plt.legend()
    plt.grid(True)
    plt.savefig("plots_out/bus-exam1.png", dpi=150)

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
    plt.savefig("plots_out/entropy_reduction.png", dpi=150)
