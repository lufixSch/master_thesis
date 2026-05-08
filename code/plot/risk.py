import numpy as np
import matplotlib.pyplot as plt

from .util import savefig, set_font_sizes
from ..const import PLOT_DIR


def _risk_score(t: np.ndarray, R0: float, RT: float, T: float, k: float):
    return R0 + (RT - R0) / (1 + np.exp(-k * (t - (T / 2))))


def plot_risk(risks: list[tuple[float, float, float]], k: float, cutoff: float):
    """Plot multiple risk functions with different initial and final risks.

    Each risk tuple is (R0, RT, T) where T is the duration for that sequence.
    All sequences are aligned to end at the same timestep.
    """

    max_T = max(r[2] for r in risks)

    plt.figure(figsize=(6, 4))
    for R0, RT, T in risks:
        start = max_T - T
        t_seq = np.linspace(start, max_T, 1000)
        y = _risk_score(t_seq - start, R0, RT, T, k)
        (line,) = plt.plot(t_seq, y, label=f"R0={R0}, RT={RT}, T={T}")
        plt.plot(start, y[0], "o", markersize=6, color=line.get_color())

    plt.axvline(max_T - cutoff, color="red", linestyle="--", linewidth=1)

    plt.xticks(np.arange(0, max_T + 1, 24))
    plt.xlabel("Time (h)")
    plt.ylabel("Risk")
    #plt.legend()

    plt.grid(True)
    plt.tight_layout()


if __name__ == "__main__":
    set_font_sizes(12, 22, 18)
    plot_risk(
        [
            (0.1, 0.5, 168),
            (0.8, 0.75, 144),
            (0.6, 0.25, 120),
        ],
        0.2,
        72,
    )
    savefig(PLOT_DIR / "risk.pdf")
