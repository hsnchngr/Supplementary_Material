"""Figure 12 (measured QoT, Fraunhofer HHI Experimental Dataset 01) from sonuclar/hhi_qot.json."""
import sys, json
sys.path.insert(0, "kod")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
from matplotlib.text import Text
from figstyle import *

O = json.load(open("sonuclar/hhi_qot.json"))
# legends: figstyle text size (7.5 pt), white backing flush with the axes corner so that no grid line runs through the text, drawn below the spines
LEG = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=1, fancybox=False, borderpad=0.25, borderaxespad=0, labelspacing=0.25, handletextpad=0.5)
fig, axs = plt.subplots(1, 3, figsize=(DW, 2.15), gridspec_kw=dict(width_ratios=[1, 1.36, 1]))

# (a) relative power of the edge channels against the channel count, at each measured point of the line
ax = axs[0]
cols = [("launch1", "Launch of span 1", "#9fc3ee"), ("launch2", "Launch of span 2", "#5f9de3"), ("launch3", "Launch of span 3", C["MPC"]), ("line_out", "Line output", "#123f7a")]
for key, lab, col in cols:
    for q, ls, mk in ((79, "-", "o"), (0, "--", "s")):
        v = np.array(O["tilt_curves"][key][str(q)])
        ax.plot(v[:, 0], v[:, 1], ls=ls, color=col, marker=mk, ms=3.5, lw=1.1, label=lab if q == 79 else None)
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xlabel("Active channels"); ax.set_ylabel("Channel power minus mean (dB)"); ax.set_ylim(-5.0, 1.6)
l1 = ax.legend(loc="lower left", handlelength=1.5, **LEG); l1.set_zorder(2.2)
ax.add_artist(l1)
ax.legend([Line2D([], [], color=INK2, lw=1.1, marker="o", ms=3.5), Line2D([], [], color=INK2, lw=1.1, ls=(1.7, (3.7, 1.6)), marker="s", ms=3.5)], ["196.05 THz", "192.10 THz"],
          loc="lower right", bbox_to_anchor=(1, 1.04), ncol=2, handlelength=1.6, columnspacing=1.0, **{**LEG, "borderpad": 0})
style(ax); tag(ax, "a")

# (b) error against calibration configurations
ax = axs[1]
F = O["few_shot"]; K = [int(k) for k in F]
series = [("phys_cal", "Physics, flat powers", C["Physics"], "^", "--"), ("phys_tilt", "Physics + tilt model", C["UA-MPC"], "D", "-"),
          ("phys_tel", "Physics + measured powers", C["MPC"], "o", "-"), ("gb", "Gradient boosting", C["MLP"], "v", "-"), ("hyb", "Physics + boosting", C["LSTM"], "P", ":")]
for key, lab, col, mk, ls in series:
    kk = [k for k in K if F[str(k)][key] is not None]
    ax.plot(kk, [F[str(k)][key] for k in kk], color=col, marker=mk, ms=3.8, lw=1.1, ls=ls, label=lab)
ax.set_xscale("log"); ax.set_xticks(K); ax.set_xticklabels([str(k) for k in K]); ax.minorticks_off()
ax.set_ylim(0, 0.62); ax.set_xlabel("Calibration configurations K (382 = all)"); ax.set_ylabel("Held out SNR MAE (dB)")
x0, x1 = np.log10(ax.get_xlim()); f = (np.log10(4.9) - x0) / (x1 - x0)   # backing starts just left of the K = 5 grid line, so no grid stubs remain beside it
ax.legend(loc="upper left", bbox_to_anchor=(f, 0, 1 - f, 1), mode="expand", handlelength=2.1, **LEG).set_zorder(2.2)
style(ax); tag(ax, "b")

# (c) 99% conformal margin and the outage it gives
class _TextHandle(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        return [Text(width / 2 - xdescent, height / 2 - ydescent, orig_handle.get_text(), fontsize=7, color=INK2, ha="center", va="center_baseline", transform=trans)]

ax = axs[2]
Ks = ["10", "20", "50", "382"]; x = np.arange(len(Ks)); w = 0.36
for j, (key, lab, col) in enumerate((("conformal", "Flat powers", C["Physics"]), ("conformal_tel", "Measured powers", C["MPC"]))):
    m = [O[key][k]["0.99"]["margin_db"] for k in Ks]; o = [O[key][k]["0.99"]["outage"] * 100 for k in Ks]
    ax.bar(x + (j - 0.5) * w, m, w * 0.92, color=col, alpha=0.9, label=lab)
    for xx, mm, oo in zip(x + (j - 0.5) * w, m, o):
        ax.annotate(f"{oo:.1f}%", (xx, mm), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK2, rotation=90)
ax.axhline(1.0, color=INK2, lw=1.0, ls=":", label="Fixed 1 dB")
ax.set_xticks(x); ax.set_xticklabels(Ks); ax.set_xlabel("Calibration configurations K"); ax.set_ylabel("99% conformal SNR margin (dB)")
ax.set_ylim(0, 1.6); ax.set_yticks([0, 0.5, 1.0, 1.5])
h, l = ax.get_legend_handles_labels(); note = Text(0, 0, "%")
ax.legend(h[1:] + h[:1] + [note], l[1:] + l[:1] + ["Held out outage"], loc="upper right", handlelength=1.2, handler_map={Text: _TextHandle()}, **LEG).set_zorder(2.2)
style(ax); ax.grid(False, axis="x"); tag(ax, "c")
fig.tight_layout(pad=0.18, w_pad=0.9); save(fig, "fig14_measured_qot")
print("ok")
