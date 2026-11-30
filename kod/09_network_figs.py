"""Figures 10 to 12 and the network numbers: transient GSNR penalties, margin allocation with calibration and test seeds, capacity and energy."""
import sys, json, collections
sys.path.insert(0, "kod")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ctrl
from figstyle import *

R = json.load(open("sonuclar/network.json"))
A = json.load(open("sonuclar/numbers_a.json"))
POLS = ["AGC", "FF", "MPC", "UA-MPC"]
DN = lambda p: p.replace("-", " ")  # displayed name, no hyphen
CAL, TEST = (0, 1, 2, 3), (4, 5, 6, 7)
OUT = {}


def sel(**kw):
    return [r for r in R if all(r.get(k, None if k not in ("load", "drop_l", "alpha_err") else {"load": 1.0, "drop_l": 0.0, "alpha_err": 0.0}[k]) == v for k, v in kw.items())]


def cq(x, alpha):
    x = np.sort(np.asarray(x)); n = len(x)
    return float(x[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)])


def half_split(v):
    """Disjoint seed split for the sensitivity groups: the lower half of the seeds calibrates, the upper half tests."""
    sd = sorted({c["seed"] for c in v}); h = sd[:max(1, len(sd) // 2)]
    return [c for c in v if c["seed"] in h], [c for c in v if c["seed"] not in h]


def allocate(cases_cal, cases_test, mode, alpha=0.01):
    """mode: 'conf' margin is the conformal (1-alpha) quantile of calibration penalties, 'mean' is the point estimate, or a float in dB."""
    pc = np.concatenate([c["pen"] for c in cases_cal])
    M = cq(pc, alpha) if mode == "conf" else (float(np.mean(pc)) if mode == "mean" else float(mode))
    tot_r, tot_ok, n, out = 0.0, 0.0, 0, 0
    for c in cases_test:
        g0 = np.array(c["g0"]); gmin = g0 - np.array(c["pen"])
        rate, fmt = ctrl.assign_formats(g0, M)
        req = np.array([ctrl.REQ[f] if f >= 0 else np.inf for f in fmt])
        ok = gmin >= req
        tot_r += rate.sum() / 1e3; tot_ok += (rate * ok).sum() / 1e3; n += len(g0); out += (~ok & (fmt >= 0)).sum()
    k = len(cases_test)
    return dict(M=M, cap=tot_r / k, cnet_min=tot_ok / k, outage=out / max(n, 1))


def main_table():
    T = {}
    for spans in (5, 10, 20, 30):
        for drop in (0.2, 0.5, 0.8):
            for p in POLS:
                cs = [r for r in sel(group="main", spans=spans, drop_c=drop) if r["name"] == p]
                cal = [c for c in cs if c["seed"] in CAL]; te = [c for c in cs if c["seed"] in TEST]
                pen = np.concatenate([c["pen"] for c in cs])
                d = dict(g0=float(np.mean(np.concatenate([c["g0"] for c in cs]))), pen_mean=float(pen.mean()), pen95=float(np.percentile(pen, 95)), pen99=float(np.percentile(pen, 99)),
                         peak_last=float(np.mean([c["span_peak"][-1] for c in cs])), energy=float(np.mean([c["energy"] for c in cs])), n=len(cs))
                d["conf"] = allocate(cal, te, "conf"); d["mean"] = allocate(cal, te, "mean"); d["static3"] = allocate(cal, te, 3.0); d["static0"] = allocate(cal, te, 0.0)
                T[f"{spans}_{drop}_{p}"] = d
    return T


FH = 1.85  # height of every figure of this script (in)
LG = dict(frameon=True, fancybox=False, facecolor="white", edgecolor="none", framealpha=1.0, fontsize=8, borderpad=0.4, borderaxespad=0)


def leg(ax, *a, **k):
    """Legend inside an axes: an opaque box flush with the axes edge, so no grid line runs through its text and no grid stub is left beside it."""
    for sp in ax.spines.values(): sp.set_zorder(6)
    return ax.legend(*a, **{**LG, **k})


WB = dict(boxstyle="square,pad=0.1", fc="white", ec="none")  # white backing of a note that sits on the grid


def snap(fig, pad=0.02):
    """Move the outer subplot edges until the tight bounding box equals the nominal figure size, so the saved file is exactly figsize.
    Text is measured at the 600 dpi of the PNG, which also matches the unhinted metrics of the PDF and SVG."""
    w, h = fig.get_size_inches(); d = fig.dpi; fig.set_dpi(600)
    for _ in range(5):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer()); sp = fig.subplotpars
        fig.subplots_adjust(left=sp.left + (pad - bb.x0) / w, right=sp.right - (bb.x1 - (w - pad)) / w,
                            bottom=sp.bottom + (pad - bb.y0) / h, top=sp.top - (bb.y1 - (h - pad)) / h)
    fig.set_dpi(d)


def fig10():
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    fig, axs = plt.subplots(1, 2, figsize=(DW, FH), gridspec_kw=dict(width_ratios=[1, 2.1]))
    ax = axs[0]
    lv = np.array(A["steady"]["rel"]["levels"]); cv = np.array(A["steady"]["rel"]["cov"])
    ax.plot([0, 1], [0, 1], color=INK2, lw=1.0, ls=":")
    ax.plot(lv, cv, color=C["Hybrid"], marker="o")
    st = A["steady"]
    sc = dict(s=22, zorder=4, edgecolor="white", linewidths=0.4)
    XO = {"booster": 0.865, "preamp": 0.90, "C": 0.935, "L": 0.97}  # markers of the 90% level, spread horizontally so that none is hidden
    for typ, mk in (("booster", "s"), ("preamp", "D")):
        ax.scatter([XO[typ]], [st[typ]["cov"]["zero"]], marker=mk, color=C["AGC"], **sc)
        ax.scatter([XO[typ]], [st[typ]["cov"]["few"]], marker=mk, color=C["Hybrid"], **sc)
    for b, mk in (("C", "o"), ("L", "^")):
        ax.scatter([XO[b]], [A["transient"][f"uq_{b}"]["cov"]], marker=mk, color=C["UA-MPC"], **sc)
        ax.scatter([XO[b]], [A["transient"][f"uq_{b}"]["raw_cov"]], marker=mk, color=C["None"], **sc)
    mk_ = lambda m, c: Line2D([], [], ls="none", marker=m, color=c, ms=4.6, mec="white", mew=0.4)
    h = [Line2D([], [], color=C["Hybrid"], marker="o"), (mk_("s", C["AGC"]), mk_("D", C["AGC"])), (mk_("s", C["Hybrid"]), mk_("D", C["Hybrid"])),
         (mk_("o", C["UA-MPC"]), mk_("^", C["UA-MPC"])), (mk_("o", C["None"]), mk_("^", C["None"])), Line2D([], [], ls="none"), Line2D([], [], ls="none")]
    l = ["Steady state, recalibrated", "Steady, other device, zero shot", "Steady, recalibrated (90%)", "Transient, conformal (90%)", "Transient, raw ensemble (90%)",
         "Square, diamond: booster, preamp", "Circle, triangle: C, L band"]
    ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Observed coverage"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
    lg = ax.legend(h, l, frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.09, 0.5), handlelength=2.0, labelspacing=0.45, borderpad=0, borderaxespad=0,
                    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    for t in lg.get_texts()[-2:]: t.set_fontsize(7); t.set_color(INK2)
    style(ax); tag(ax, "a")
    ax = axs[1]
    T = OUT["main"]
    x = np.arange(4); w = 0.38
    for i, (mode, lab, alpha) in enumerate((("mean", "Mean penalty margin", 0.45), ("conf", "99% conformal margin", 1.0))):
        v = [T[f"20_0.8_{p}"][mode]["outage"] * 100 for p in POLS]
        ax.bar(x + (i - 0.5) * w, v, width=w * 0.92, color=[C[p] for p in POLS], alpha=alpha, edgecolor="white", lw=0.5)
        ax.bar([0], [0], color="#8a8983", alpha=alpha, label=lab)
        for xx, vv in zip(x + (i - 0.5) * w, v): ax.annotate(f"{vv:.1f}", (xx, vv), (0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([f"{DN(p)}\n$M$ = {T[f'20_0.8_{p}']['conf']['M']:.1f} dB" for p in POLS])
    ax.set_ylabel("Outage of surviving\nchannels (%)"); ax.set_ylim(0, 50); ax.set_yticks(np.arange(0, 41, 10))
    leg(ax, loc="upper left", handlelength=1.2); style(ax, grid=False); tag(ax, "b")
    fig.tight_layout(pad=0.3, w_pad=1.2); snap(fig); save(fig, "fig10_uncertainty")


def fig11():
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 2, figsize=(DW, FH))
    ax = axs[0]
    for drop, ls in ((0.5, "--"), (0.8, "-")):
        for p in POLS:
            cs = [r for r in sel(group="main", spans=20, drop_c=drop) if r["name"] == p]
            y = np.mean([np.array(c["span_pos"]) for c in cs], 0)
            ax.plot(np.arange(1, 21), y, color=C[p], ls=ls, marker=MK[p], markevery=3, label=DN(p) if drop == 0.8 else None)
    ax.set_xlabel("Span index"); ax.set_ylabel("Max positive launch\nexcursion, survivors (dB)"); ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(2, 16)
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, lw=1.4), Line2D([], [], color=INK2, lw=1.4, ls="--")]; l += ["80% drop", "50% drop"]
    leg(ax, h, l, ncol=3, loc="upper left", columnspacing=1.2, handlelength=2.0); style(ax); tag(ax, "a")
    ax = axs[1]
    for p in POLS:
        sv = [r for r in sel(group="main", spans=20, drop_c=0.8) if r["name"] == p and r["seed"] == 0]
    for p, key in (("AGC", "AGC"), ("FF", "FF"), ("MPC", "MPC"), ("UA-MPC", "UA-MPC")):
        try:
            z = np.load(f"sonuclar/net_trace_20_80_{key}.npz")
        except FileNotFoundError:
            continue
        t = (z["t"] - 6e-3) * 1e3
        q = np.percentile(z["G"] - z["g0"][None], 5, axis=1)
        ax.plot(t, q, color=C[p], label=DN(p), lw=2.6 if p == "MPC" else 1.4, zorder=3 if p == "UA-MPC" else 2)
    ax.axhline(-(17.0 - ctrl.REQ[2]), color=INK2, lw=1.0, ls=":")
    ax.annotate("16QAM limit at 17 dB", (5.9, -(17.0 - ctrl.REQ[2])), (0, 2), textcoords="offset points", fontsize=7, color=INK2, ha="right", va="bottom", bbox=WB)
    ax.set_xlim(-2.5, 6); ax.set_xlabel("Time from the event at the transmitter (ms)"); ax.set_ylabel("GSNR change of survivors,\n5th percentile (dB)")
    leg(ax, ncol=2, loc="upper right", columnspacing=1.2, handlelength=1.6); style(ax); tag(ax, "b")
    fig.tight_layout(pad=0.3, w_pad=1.2); snap(fig); save(fig, "fig11_multispan")


def fig12():
    fig, axs = plt.subplots(1, 2, figsize=(DW, FH))
    ax = axs[0]
    pts = []
    for r in sel(group="pareto"):
        pts.append((r["name"], r.get("pch"), r["energy"], r))
    G = collections.defaultdict(list)
    for nm, pch, e, r in pts: G[(nm, pch)].append(r)
    xs, ys, cs, ms = [], [], [], []
    for (nm, pch), v in sorted(G.items(), key=lambda k: (k[0][0], k[0][1])):
        cal = [c for c in v if c["seed"] in (0, 1)]; te = [c for c in v if c["seed"] in (2, 3)]
        a = allocate(cal, te, "conf")
        xs.append(np.mean([c["energy"] for c in v])); ys.append(a["cnet_min"]); cs.append(np.mean([c["span_pos"][-1] for c in v])); ms.append(nm)
        OUT.setdefault("pareto", {})[f"{nm}_{pch}"] = dict(energy=xs[-1], cnet=ys[-1], peak=cs[-1], M=a["M"], outage=a["outage"])
    xs, ys, cs = map(np.array, (xs, ys, cs))
    pl = [k[1] for k in sorted(G, key=lambda k: (k[0], k[1]))]
    for p in POLS:
        i = [k for k, m in enumerate(ms) if m == p]
        o = np.argsort(xs[i])
        ax.plot(xs[i][o], ys[i][o], color=C[p], lw=1.0, alpha=0.7)
        ax.scatter(xs[i], ys[i], color=C[p], marker=MK[p], s=52 if p == "MPC" else 22, edgecolor="white", lw=0.4, zorder=3, label=DN(p))
        if p in ("AGC", "MPC"):
            ks = sorted(i, key=lambda k: pl[k])
            for k in (ks[0], ks[-1]):
                ax.annotate(f"{pl[k]:+.1f} dBm".replace("-", "\u2212"), (xs[k], ys[k]), (-3, 6) if k == ks[0] else (4, 3), textcoords="offset points", fontsize=7, color=C[p])
    P = sorted(zip(xs, ys)); front = []; best = -1
    for x_, y_ in P:
        if y_ > best: front.append((x_, y_)); best = y_
    f = np.array(front); ax.step(f[:, 0], f[:, 1], where="post", color=INK, lw=1.0, ls=":")
    ax.set_xlabel("Pump energy over the run, all stages (J)"); ax.set_ylabel(r"$C_{\mathrm{net}}$ after margin (Tb/s)")
    ax.set_xlim(xs.min() - 0.002, xs.max() + 0.007); ax.set_ylim(11.6, 26.8)
    ax.set_xticks(np.arange(0.28, 0.3151, 0.01)); ax.set_xticklabels([f"{v:.2f}" for v in np.arange(0.28, 0.3151, 0.01)]); ax.set_yticks(np.arange(12.5, 25.1, 2.5))
    leg(ax, loc="center right", bbox_to_anchor=(1.0, 0.45), handlelength=1.0, handletextpad=0.5); style(ax); tag(ax, "a")
    ax = axs[1]
    loads = [0.5, 0.75, 1.0]; x = np.arange(3); w = 0.2
    for j, p in enumerate(POLS):
        vals = []
        for ld in loads:
            v = [r for r in (sel(group="load", spans=20, drop_c=0.5, load=ld) if ld < 1 else sel(group="main", spans=20, drop_c=0.5)) if r["name"] == p]
            a = allocate([c for c in v if c["seed"] in CAL], [c for c in v if c["seed"] in TEST], "conf"); vals.append(a["cnet_min"])
            OUT.setdefault("loads", {})[f"{p}_{ld}"] = a
        ax.bar(x + (j - 1.5) * w, vals, width=w * 0.92, color=C[p], label=DN(p), edgecolor="white", lw=0.4)
    ax.set_xticks(x); ax.set_xticklabels(["50%", "75%", "100%"]); ax.set_xlabel("Traffic load before a 50% C band drop (20 spans)"); ax.set_ylabel("Net rate of\nsurvivors (Tb/s)")
    leg(ax, ncol=2, loc="upper left", columnspacing=1.2, handlelength=1.2); style(ax); ax.xaxis.grid(False); tag(ax, "b")
    fig.tight_layout(pad=0.3, w_pad=1.2); snap(fig); save(fig, "fig12_capacity")


if __name__ == "__main__":
    OUT["main"] = main_table()
    for g in ("cl_drop", "ldrop", "alpha", "jit", "delay", "lead", "pareto_w"):
        G = collections.defaultdict(list)
        for r in R:
            if r["group"] == g: G[(r["name"], r.get("jitter"), r.get("delay"), r.get("lead"))].append(r)
        for k, v in G.items():
            pen = np.concatenate([c["pen"] for c in v])
            OUT[f"{g}|{k}"] = dict(pen_mean=float(pen.mean()), pen95=float(np.percentile(pen, 95)), peak_last=float(np.mean([c["span_pos"][-1] for c in v])),
                                   energy=float(np.mean([c["energy"] for c in v])), n=len(v), conf=allocate(*half_split(v), "conf"))
    fig10(); fig11(); fig12()
    json.dump(OUT, open("sonuclar/numbers_net.json", "w"), indent=1)
    T = OUT["main"]
    for k, v in T.items():
        print(k, {a: round(b, 2) for a, b in v.items() if not isinstance(b, dict)}, "conf", {a: round(b, 3) for a, b in v["conf"].items()}, "mean_out", round(v["mean"]["outage"], 3), "s3", round(v["static3"]["cnet_min"], 2), round(v["static3"]["outage"], 3))
