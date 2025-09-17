from pathlib import Path
import matplotlib.pyplot as plt


def savefig(path: Path):
    """Save figure (and log save directory)"""

    plt.savefig(path)
    print(f"Saved figure: {path}")
