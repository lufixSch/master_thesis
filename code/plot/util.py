from pathlib import Path
import matplotlib.pyplot as plt


def savefig(dir: Path):
    """Save figure (and log save directory)"""

    plt.savefig(dir)
    print(f"Saved figure: {dir}")
