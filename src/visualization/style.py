import matplotlib.pyplot as plt

def set_default_style():
    plt.style.use("seaborn-v0_8-muted")
    plt.rcParams.update({
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "figure.dpi": 120,
        "grid.alpha": 0.4,
    })
