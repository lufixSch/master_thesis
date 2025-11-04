from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def savefig(path: Path):
    """Save figure (and log save directory)"""

    plt.savefig(path)
    print(f"Saved figure: {path}")


def get_color(i: int):
    """Returns a color from the matlab tableau color table based on the integer provided

    The first color (blue) is skipped
    """

    return list(mcolors.TABLEAU_COLORS.values())[
        (i % (len(mcolors.TABLEAU_COLORS.values()) - 1)) + 1
    ]
