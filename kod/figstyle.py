"""Shared figure style: fixed colour per method, thin marks, recessive axes, print sizes for IEEE columns."""
import matplotlib as mpl
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.875  # subscripts of 8 pt labels stay at 7 pt
SW, DW = 3.5, 7.16
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
C = {"None": "#8a8983", "AGC": "#eb6834", "FF": "#eda100", "MPC": "#2a78d6", "UA-MPC": "#1baf7a", "Ref": "#0b0b0b",
     "MLP": "#e87ba4", "LSTM": "#6250d6", "PINN": "#008300", "Neural ODE": "#e34948", "Physics": "#eda100", "Hybrid": "#2a78d6"}
MK = {"AGC": "s", "FF": "^", "MPC": "o", "UA-MPC": "D", "None": "x", "MLP": "v", "LSTM": "P", "PINN": "X", "Neural ODE": "*", "Physics": "^", "Hybrid": "o"}
mpl.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.4, "lines.markersize": 3.8,
                     "pdf.fonttype": 42, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.grid": False})


def style(ax, grid=True):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


def tag(ax, l, x=-0.02, y=1.04):
    ax.text(x, y, f"({l})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right" if x < 0 else "left", color=INK)


def save(fig, name):
    import os
    os.makedirs("sekiller/svg", exist_ok=True)
    fig.savefig(f"sekiller/{name}.pdf")
    fig.savefig(f"sekiller/svg/{name}.svg")
    fig.savefig(f"sekiller/{name}.png", dpi=600)
    import matplotlib.pyplot as plt
    plt.close(fig)
