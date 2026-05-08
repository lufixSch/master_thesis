from pathlib import Path
from matplotlib.container import BarContainer
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def savefig(path: Path, close: bool = True):
    """Save figure (and log save directory)"""

    plt.savefig(path)
    print(f"Saved figure: {path}")

    if close:
        plt.clf()
        plt.close()


def get_color(i: int):
    """Returns a color from the matlab tableau color table based on the integer provided

    The first color (blue) is skipped
    """

    return list(mcolors.TABLEAU_COLORS.values())[
        (i % (len(mcolors.TABLEAU_COLORS.values()) - 1)) + 1
    ]


def style_bar_plot(
    bars: BarContainer, ylabel: str, values: list[float], unit: str = ""
):
    """Style Bar plot and add values"""

    plt.ylabel(ylabel)
    plt.ylim(0, max(values) * 1.15)
    plt.xticks(rotation=45, ha="right")

    for bar, val in zip(bars, values):
        height = bar.get_height()
        plt.annotate(
            # f"{val:.2f}{unit}",
            (
                f"{val:.0e}"
                if abs(val) < 1e-3
                else f"{val:.0f}"
                if abs(val) >= 10
                else f"{val:.2f}"
            )
            + unit,
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    plt.margins(x=0)
    plt.xlim(-0.6, len(values) - 0.4)
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()


def set_font_sizes(default: int, h1: int, h2: int):
    """Set Matplotlib global font sizes using primary and secondary sizes"""

    plt.rcParams["font.size"] = default
    plt.rcParams["axes.titlesize"] = h1
    plt.rcParams["axes.labelsize"] = h2
    plt.rcParams["xtick.labelsize"] = h2
    plt.rcParams["ytick.labelsize"] = h2
    plt.rcParams["legend.fontsize"] = h2
    plt.rcParams["figure.titlesize"] = h1
