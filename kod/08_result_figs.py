"""Figures 4, 7, 8, 9, 13 and the numbers behind Tables 6 and 7 that do not need the network run."""
import sys, json, collections
sys.path.insert(0, "kod")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figstyle import *
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 0.875  # sub and superscripts of the 8 pt labels come out at 7 pt, the floor of the figure standard
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import NullFormatter
LEG = 8  # legend text size of the figure standard
NAME = {"Hybrid": "Hybrid twin", "Physics": "Physics core"}  # display names of the figure standard

S = json.load(open("sonuclar/steady.json"))
T = json.load(open("sonuclar/transient.json"))
R = json.load(open("sonuclar/control.json"))
NUM = {}
f = lambda L, g: float(np.mean([g(x) for x in L]))


def fig7():
    fig, axs = plt.subplots(2, 2, figsize=(DW, 3.4)); axs = axs.ravel()
    ax = axs[0]
    import importlib.util as iu, torch
    sp = iu.spec_from_file_location("st", "kod/02_steady.py"); st = iu.module_from_spec(sp); sp.loader.exec_module(st)
    dev = "rdm1-co1"
    c = json.load(open(f"sonuclar/core_booster_{dev}.json"))
    core = {float(k): dict(b=np.array(v["b"]), D=np.array(v["D"]), delta=v["delta"]) for k, v in c.items()}
    nets = []
    for sd in torch.load(f"sonuclar/steady_booster_{dev}.pt"):
        n = st.Net(); n.load_state_dict(sd); n.eval(); nets.append(n)
    Dd = st.load("data/parsed_booster.npz")
    isd = (Dd["dev"] == dev) & (Dd["gt"] == 18.0)
    pool = np.where(isd & ~st.is_test(Dd["cfg"]))[0]; te = np.where(isd & st.is_test(Dd["cfg"]))[0]
    rng = np.random.default_rng(3)
    ca = st.sub(Dd, st.calib_sets(pool, Dd, rng, 20))
    db = st.bias_update(st.gains(ca) - (st.core_predict(core, ca) + st.predict(nets, st.features(ca)).mean(0)), ca["mask"].astype(float))
    cnt = Dd["mask"][te].sum(1)
    picks = [("full load", te[np.argmax(cnt)], 0.0, "#2a78d6"), ("half load", te[np.argmin(np.abs(cnt - 48))], -1.0, "#eb6834"), ("12 channels", te[np.argmin(np.abs(cnt - 12))], -2.0, "#1baf7a")]
    q = f([x for x in S if x["typ"] == "booster"], lambda x: x["width_few"]) / 2
    ch = np.arange(1, 96)
    for lab, i, off, col in picks:
        d1 = st.sub(Dd, np.array([i]))
        Rr = st.predict(nets, st.features(d1)); p = st.core_predict(core, d1)[0] + Rr.mean(0)[0] + db
        y = st.gains(d1)[0]; m = d1["mask"][0]
        sg = q * (Rr.std(0)[0] + 0.02) / np.mean(Rr.std(0)[0] + 0.02)
        ax.fill_between(ch, np.where(m, p - sg, np.nan) + off, np.where(m, p + sg, np.nan) + off, color=col, alpha=0.2, lw=0)
        ax.plot(ch[m], y[m] + off, ls="none", marker="o", ms=3.5, mfc="white", mec=col, mew=0.6, zorder=2)
        ax.plot(ch, np.where(m, p, np.nan) + off, color=col, lw=1.0, zorder=3)  # prediction on top, else the 95 markers of a trace hide it
        mm = np.r_[False, m, False]; iso = m & ~mm[:-2] & ~mm[2:]  # a line cannot show a channel without active neighbours, a dash of the same weight can
        ax.plot(ch[iso], p[iso] + off, ls="none", marker="_", ms=3.5, mew=1.0, color=col, zorder=3)
        ax.text(98, np.nanmean(np.where(m, p, np.nan)[-20:]) + off, lab.capitalize() + (f"\n(\u2212{-off:.0f} dB)" if off else ""), fontsize=7, color=col, va="center", linespacing=1.0)
    ax.legend([Line2D([], [], color=INK2, lw=1.0), Line2D([], [], ls="none", marker="o", ms=3.5, mfc="white", mec=INK2, mew=0.6), Patch(fc=INK2, alpha=0.2, lw=0)],
              ["Hybrid twin", "Measured", "90% interval"], frameon=False, fontsize=LEG, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, handlelength=1.4, columnspacing=1.2, borderaxespad=0.0, borderpad=0.25)  # on the line of the panel label
    ax.set_xlim(0, 120); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("Channel index (191.35 to 196.05 THz)"); ax.set_ylabel("Gain (dB), offset for clarity"); style(ax); tag(ax, "a")
    ax = axs[1]
    data, pos, cols = [], [], []
    for i, typ in enumerate(("booster", "preamp")):
        rr = [x for x in S if x["typ"] == typ]
        for j, (lab, g) in enumerate((("MLP K=0", lambda x: x["by_k"]["0"]["mlp"]["mae"]), ("Twin K=0", lambda x: x["by_k"]["0"]["hybrid"]["mae"]),
                                      ("MLP K=20", lambda x: x["by_k"]["20"]["mlp"]["mae"]), ("Twin K=20", lambda x: x["by_k"]["20"]["hybrid"]["mae"]))):
            data.append([g(x) for x in rr]); pos.append(i * 5 + j); cols.append(C["MLP"] if "MLP" in lab else C["Hybrid"])
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True, flierprops=dict(marker="o", ms=3.5, mec=INK2, mew=0.6), medianprops=dict(color=INK, lw=1.0),
                    whiskerprops=dict(lw=1.0, color=INK2), capprops=dict(lw=1.0, color=INK2))
    for b, c, p in zip(bp["boxes"], cols, pos):
        b.set_facecolor(c); b.set_alpha(0.35 if p % 5 < 2 else 0.85); b.set_edgecolor(INK2); b.set_linewidth(0.8)
    ax.set_xticks([0.5, 2.5, 5.5, 7.5]); ax.set_xticklabels(["Zero shot", "K = 20", "Zero shot", "K = 20"])
    pair = lambda k: (Patch(fc=C[k], alpha=0.35, ec=INK2, lw=0.5), Patch(fc=C[k], alpha=0.85, ec=INK2, lw=0.5))
    ax.legend([pair("MLP"), pair("Hybrid")], ["MLP", "Hybrid twin"], frameon=False, fontsize=LEG, ncol=2, loc="upper right", handlelength=2.2, columnspacing=1.2, borderaxespad=0.1,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)})
    ax.set_ylim(0, 0.47)
    ax.set_ylabel("Per device MAE (dB)"); style(ax); ax.grid(False, axis="x"); tag(ax, "b")
    fig.canvas.draw()  # group names of panel b sit on the line of the x label of panel a
    drop = (axs[0].bbox.y0 - axs[0].xaxis.label.get_window_extent().y1) * 72 / fig.dpi
    for xc, s in ((1.5, "Booster (8 devices)"), (6.5, "Preamplifier (8 devices)")):
        ax.annotate(s, (xc, 0), xycoords=("data", "axes fraction"), xytext=(0, -drop), textcoords="offset points", ha="center", va="top", fontsize=8, color=INK)
    ax = axs[2]
    Ks = [0, 1, 2, 5, 10, 20, 50]
    for nm, key, ls in (("Hybrid twin", "hybrid", "-"), ("Physics core", "core", "--"), ("MLP, fine tuned", "mlp", "-")):
        y = [f(S, lambda x: x["by_k"][str(k)][key]["mae"]) for k in Ks]
        col = C["Hybrid"] if key == "hybrid" else (C["Physics"] if key == "core" else C["MLP"])
        ax.plot(np.array(Ks) + 0.5, y, ls=ls, marker=MK["Hybrid"] if key == "hybrid" else ("^" if key == "core" else "v"), color=col, label=nm)
    ax.set_xscale("log"); ax.set_xticks(np.array(Ks) + 0.5); ax.set_xticklabels(Ks); ax.minorticks_off()
    ax.set_xlabel("Calibration spectra K"); ax.set_ylabel("MAE (dB), 16 devices"); ax.set_ylim(0.05, 0.196); ax.set_yticks([0.05, 0.1, 0.15]); ax.legend(frameon=False, fontsize=LEG, borderaxespad=0.1); style(ax); tag(ax, "c")
    ax = axs[3]
    Hh = json.load(open("sonuclar/hhi.json"))
    for typ, ls in (("booster", "-"), ("preamp", "--")):
        Kh = [k for k in Hh[typ] if k.isdigit()]
        for nm, key, mk in (("Hybrid twin", "twin", "o"), ("MLP", "mlp", "v"), ("Static", "static", "s")):
            col = C["Hybrid"] if key == "twin" else (C["MLP"] if key == "mlp" else C["None"])
            ax.plot([int(k) for k in Kh], [Hh[typ][k][key]["mae"] for k in Kh], ls=ls, marker=mk, color=col, label=nm if typ == "booster" else None)
    ax.set_xscale("log", base=2); ax.set_xlabel("Calibration spectra K (HHI)"); ax.set_ylabel("MAE (dB)"); ax.set_ylim(0.0, 0.33)
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], color=INK2, lw=1.4), Line2D([], [], color=INK2, lw=1.4, ls="--")]; l += ["Booster", "Preamplifier"]
    ax.legend(h, l, frameon=False, fontsize=LEG, ncol=2, loc="upper right", handlelength=2.2, columnspacing=1.2, borderaxespad=0.1)
    ax.text(0.02, 0.03, "Fraunhofer HHI, models trained on COSMOS only", transform=ax.transAxes, fontsize=7, color=INK2)
    ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32"]); ax.minorticks_off()
    style(ax); tag(ax, "d")
    fig.tight_layout(pad=0.3); save(fig, "fig07_steady")
    # table 6 numbers
    tab = {}
    for typ in ("booster", "preamp"):
        rr = [x for x in S if x["typ"] == typ]
        tab[typ] = {m: dict(zero=f(rr, lambda x: x["by_k"]["0"][m]["mae"]), few_mae=f(rr, lambda x: x["by_k"]["20"][m]["mae"]), few_rmse=f(rr, lambda x: x["by_k"]["20"][m]["rmse"]),
                            r2=f(rr, lambda x: x["by_k"]["20"][m]["r2"]), few5=f(rr, lambda x: x["by_k"]["5"][m]["mae"]), few1=f(rr, lambda x: x["by_k"]["1"][m]["mae"])) for m in ("hybrid", "mlp", "core")}
        tab[typ]["cov"] = dict(zero=f(rr, lambda x: x["cov_zero"]), few=f(rr, lambda x: x["cov_few"]), wz=f(rr, lambda x: x["width_zero"]), wf=f(rr, lambda x: x["width_few"]))
        tab[typ]["remeas"] = dict(zero=f(rr, lambda x: x["remeas"]["zero"]["mae"]), few=f(rr, lambda x: x["remeas"]["few20"]["mae"]))
        tab[typ]["infer_ms"] = f(rr, lambda x: x["infer_ms"]); tab[typ]["n_train"] = rr[0]["n_train"]; tab[typ]["n_test"] = int(np.sum([x["n_test"] for x in rr]))
        tab[typ]["nc_zero"] = f(rr, lambda x: x["nc_zero"]["mae"])
        tab[typ]["worst_zero"] = max((x["by_k"]["0"]["hybrid"]["mae"], x["dev"]) for x in rr)
    tab["rel"] = dict(levels=S[0]["rel_levels"], cov=np.mean([x["rel_cov"] for x in S], 0).tolist())
    NUM["steady"] = tab


def fig8():
    fig, axs = plt.subplots(1, 3, figsize=(DW, 1.95))
    names = [("Reference", None), ("Hybrid", "hybrid"), ("Neural ODE", "node"), ("PINN", "pinn"), ("LSTM", "lstm"), ("MLP", "mlp")]
    ax = axs[0]
    t = np.arange(500) * 0.05 - 5.0
    j = 1
    y = np.load("sonuclar/trace_C_hybrid_80.npz")["y"][j]; ax.plot(t, y, color=INK, lw=2.6, alpha=0.3, label="Reference")
    for lab, key in names[1:]:
        p = np.load(f"sonuclar/trace_C_{key}_80.npz")["p"][j]
        ax.plot(t, p, color=C[lab], lw=1.1, label=NAME.get(lab, lab), ls="--" if lab in ("PINN", "LSTM") else "-")
    ax.set_xlim(-0.5, 4); ax.set_xlabel("Time from an 80% drop (ms)"); ax.set_ylabel("Surviving channel gain (dB)")
    ax.legend(frameon=False, fontsize=LEG, loc="lower right", labelspacing=0.25, handlelength=1.7, borderaxespad=0.2); style(ax); tag(ax, "a")
    ax = axs[1]
    for lab, key in names[1:]:
        e = []
        for d in (50, 80):
            z = np.load(f"sonuclar/trace_C_{key}_{d}.npz"); e.append(np.abs(z["p"] - z["y"]))
        e = np.concatenate(e).mean(0)
        ax.plot(t, e, color=C[lab], lw=1.1, label=lab, ls="--" if lab in ("PINN", "LSTM") else "-")
    ax.set_yscale("log"); ax.set_xlim(-1, 15); ax.set_ylim(1e-2, 6); ax.set_xlabel("Time from the drop (ms)"); ax.set_ylabel("Absolute error (dB)")
    ax.set_yticks([1e-2, 1e-1, 1]); ax.set_yticklabels(["0.01", "0.1", "1"]); ax.yaxis.set_minor_formatter(NullFormatter()); style(ax); tag(ax, "b")
    ax = axs[2]
    G = collections.defaultdict(list)
    for r in T: G[(r["band"], r["n_tr"], r["name"])].append(r)
    lab = {"hybrid": "Hybrid", "node": "Neural ODE", "pinn": "PINN", "lstm": "LSTM", "mlp": "MLP", "phys": "Physics"}
    place = {"mlp": ((5, 0), "left", "center"), "lstm": ((5, 0), "left", "center"), "pinn": ((6, 2), "left", "center"), "node": ((0, -6), "center", "top"),
             "phys": ((-6, 0), "right", "center"), "hybrid": ((8, 6), "right", "bottom")}
    for (b, n, nm), v in G.items():
        if b != "C": continue
        x = f(v, lambda r: r["infer_ms_per_sample"] * 1e3); y = f(v, lambda r: r["test"]["rmse"])
        ax.scatter(x, y, color=C[lab[nm]], marker=MK[lab[nm]], s=26 if n == 128 else 14, edgecolor="white", lw=0.4, alpha=1 if n == 128 else 0.55, zorder=3)
        if n == 128: ax.annotate(NAME.get(lab[nm], lab[nm]), (x, y), place[nm][0], textcoords="offset points", fontsize=7, color=INK2, ha=place[nm][1], va=place[nm][2])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"Inference per step ($\mu$s)"); ax.set_ylabel("Test RMSE (dB)")
    ax.set_xlim(0.8, 150); ax.set_ylim(0.07, 1.2); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"]); ax.set_yticks([0.1, 0.2, 0.5, 1]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1"])
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.scatter([], [], s=26, color=INK2, label="128 traces"); ax.scatter([], [], s=14, color=INK2, alpha=0.55, label="16 traces")
    ax.legend(frameon=False, fontsize=LEG, loc="upper left", handletextpad=0.2, labelspacing=0.3, borderaxespad=0.1); style(ax); tag(ax, "c")
    fig.tight_layout(pad=0.3); save(fig, "fig08_transient")
    tab = {}
    for (b, n, nm), v in G.items():
        tab[f"{b}_{n}_{nm}"] = dict(rmse=f(v, lambda r: r["test"]["rmse"]), rmse_sd=float(np.std([r["test"]["rmse"] for r in v])), mae=f(v, lambda r: r["test"]["mae"]), peak=f(v, lambda r: r["test"]["peak"]),
                                   d50=f(v, lambda r: r["drop50"]["rmse"]), d80=f(v, lambda r: r["drop80"]["rmse"]), us=f(v, lambda r: r["infer_ms_per_sample"] * 1e3), train_s=f(v, lambda r: r["train_s"]))
    # transient uncertainty: ensemble spread plus split conformal on held out calibration traces
    for b in ("C", "L"):
        P = np.stack([np.load(f"sonuclar/test_pred_{b}_{s}.npz")["p"] for s in range(5)]); Pc = np.stack([np.load(f"sonuclar/cal_pred_{b}_{s}.npz")["p"] for s in range(5)])
        yt = np.load(f"data/trans_{b}_test.npz")["y"]; yc = np.load(f"data/trans_{b}_cal.npz")["y"]
        sc = np.abs(Pc.mean(0) - yc) / (Pc.std(0) + 0.01)
        q = np.quantile(sc[:, 1:], 0.9 * (1 + 1 / sc[:, 1:].size))
        st_ = np.abs(P.mean(0) - yt) / (P.std(0) + 0.01)
        tab[f"uq_{b}"] = dict(q=float(q), cov=float((st_[:, 1:] <= q).mean()), width=float((2 * q * (P.std(0) + 0.01))[:, 1:].mean()), raw_cov=float((st_[:, 1:] <= 1.645).mean()),
                              sigma_med=float(np.median(P.std(0))))
    NUM["transient"] = tab


def ctrl_get(group, **kw):
    out = []
    for r in R:
        if r["group"] != group: continue
        if all(r.get(k) == v for k, v in kw.items()): out.append(r)
    return out


def fig4():
    fig, axs = plt.subplots(1, 2, figsize=(DW, 1.75))
    for pol, lab in (("agc", "AGC"), ("ff", "FF"), ("mpc", "MPC")):
        z = np.load(f"sonuclar/ctrl_trace_{pol}_80.npz")
        t = (z["t"] - 5e-3) * 1e3
        axs[0].plot(t, z["u"].mean(0) * 1e3, color=C[lab], label=lab, marker=MK[lab], markevery=60, ms=3)
        axs[1].plot(t, (z["g"] - z["tgt"][:, None]).mean(0), color=C[lab], label=lab, marker=MK[lab], markevery=60, ms=3)
    for ax in axs:
        ax.axvspan(-2, 0, color=GRID, zorder=0); ax.axvline(0, color=INK2, lw=0.6, ls=":"); ax.set_xlim(-3, 5); style(ax)
        ax.set_xlabel("Time from the 80% drop (ms)")
    axs[0].text(-1.0, 60, "lead time\n2 ms", fontsize=7, color=INK2, va="bottom", ha="center")
    axs[1].text(-1.0, -3.6, "lead time\n2 ms", fontsize=7, color=INK2, va="bottom", ha="center")
    axs[0].set_ylabel("Mean launched pump (mW)"); axs[1].set_ylabel(r"$\Delta P_k(T)$ survivors (dB)")
    axs[1].axhspan(-0.2, 0.2, color="#cfeee0", zorder=0); axs[0].legend(frameon=False)
    tag(axs[0], "a"); tag(axs[1], "b")
    fig.tight_layout(pad=0.3); save(fig, "fig04_proactive")


def fig9():
    fig = plt.figure(figsize=(DW, 2.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.08], height_ratios=[1.5, 1])
    axs = [fig.add_subplot(gs[:, i]) for i in range(3)]
    axp = fig.add_subplot(gs[0, 3]); axt = fig.add_subplot(gs[1, 3], sharex=axp)  # panel d: peak on top, settling time below, common x axis
    pols = (("agc", "AGC"), ("ff", "FF"), ("mpc", "MPC"))
    ax = axs[0]
    for pol, lab in pols:
        z = np.load(f"sonuclar/ctrl_trace_{pol}_80.npz"); t = (z["t"] - 5e-3) * 1e3
        ax.plot(t, z["u"].mean(0) * 1e3, color=C[lab], label=lab, lw=1.2)
    ax.axvspan(-2, 0, color=GRID, zorder=0); ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.text(-1.0, 40, "Lead\ntime", fontsize=7, color=INK2, ha="center", va="bottom")
    ax.set_xlim(-2.5, 4); ax.set_ylim(0, 620); ax.set_xlabel("Time from 80% drop (ms)"); ax.set_ylabel("Mean launched pump (mW)")
    ax.legend(frameon=False, fontsize=LEG, loc="upper right", borderaxespad=0.2); style(ax); tag(ax, "a")
    ax = axs[1]
    for pol, lab in (("none", "None"),) + pols:
        z = np.load(f"sonuclar/ctrl_trace_{pol}_50.npz"); t = (z["t"] - 5e-3) * 1e3; d = z["g"] - z["tgt"][:, None]
        ax.plot(t, d.mean(0), color=C[lab], lw=1.2)
        ax.fill_between(t, np.percentile(d, 5, 0), np.percentile(d, 95, 0), color=C[lab], alpha=0.12, lw=0)
    ax.text(3.9, 2.3, "Open loop", fontsize=7, color=INK2, ha="right", va="top")  # the other colours are keyed in panel a
    ax.axhspan(-0.2, 0.2, color="#cfeee0", zorder=0); ax.set_xlim(-2.5, 4); ax.set_xlabel("Time from 50% drop (ms)"); ax.set_ylabel("Survivor gain deviation (dB)"); style(ax); tag(ax, "b")
    ax = axs[2]
    for pol, lab in pols:
        z = np.load(f"sonuclar/ctrl_trace_add_{pol}_50.npz"); t = (z["t"] - 5e-3) * 1e3; d = z["g"] - z["tgt"][:, None]
        ax.plot(t, d.mean(0), color=C[lab], lw=1.2)
    ax.axhspan(-0.2, 0.2, color="#cfeee0", zorder=0); ax.set_xlim(-2.5, 4); ax.set_xlabel("Time from 50% addition (ms)"); ax.set_ylabel("Survivor gain deviation (dB)"); style(ax); tag(ax, "c")
    drops = [0.1, 0.2, 0.3, 0.5, 0.65, 0.8]
    for pol, lab in pols:
        y = [ctrl_get("drop", policy=pol, drop=d)[0]["peak"] for d in drops]
        e = [ctrl_get("drop", policy=pol, drop=d)[0]["peak_std"] for d in drops]
        axp.errorbar(np.array(drops) * 100, y, yerr=e, color=C[lab], marker=MK[lab], capsize=2, lw=1.2, elinewidth=1.0)
        axt.plot(np.array(drops) * 100, [ctrl_get("drop", policy=pol, drop=d)[0]["settle_ms"] for d in drops], color=C[lab], marker=MK[lab], lw=1.2)
    axp.legend([Line2D([], [], color=C[lab], marker=MK[lab], lw=1.2) for _, lab in pols], [lab for _, lab in pols], frameon=False, fontsize=LEG, loc="upper left", labelspacing=0.25, handlelength=1.8, borderaxespad=0.1)
    axp.set_ylim(-0.4, 7.2); axp.set_yticks([0, 2, 4, 6]); axp.set_ylabel("Peak excursion\n(dB)"); axp.tick_params(labelbottom=False); style(axp)
    axt.set_ylim(-0.4, 4.4); axt.set_yticks([0, 2, 4]); axt.set_ylabel("Settling\ntime (ms)"); axt.set_xlabel("Dropped channels (%)"); axt.set_xticks([20, 40, 60, 80]); style(axt)
    fig.tight_layout(pad=0.3); fig.align_ylabels([axp, axt])
    tag(axp, "d", y=1 + 0.04 * axs[0].get_position().height / axp.get_position().height)  # same offset in points as the full height panels
    save(fig, "fig09_control")


def fig13():
    fig, axs = plt.subplots(1, 2, figsize=(DW, 1.9), gridspec_kw=dict(width_ratios=[1.1, 1]))
    H = ctrl_get("heat"); L = sorted({r["lead"] for r in H}); D = sorted({r["delay"] for r in H})
    M = np.array([[next(r["peak"] for r in H if r["lead"] == l and r["delay"] == d) for d in D] for l in L])
    ax = axs[0]
    im = ax.pcolormesh(np.arange(len(D) + 1) - 0.5, np.arange(len(L) + 1) - 0.5, M, cmap="Blues", vmin=1.0, vmax=3.0, edgecolors="face", linewidth=0.2)  # vector cells, sharp at any zoom
    for i in range(len(L)):
        for j in range(len(D)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 2.2 else INK)
    ax.set_xticks(range(len(D))); ax.set_xticklabels([f"{d*1e3:g}" for d in D]); ax.set_yticks(range(len(L))); ax.set_yticklabels([f"{l*1e3:g}" for l in L])
    ax.set_xlabel(r"Total control latency $\tau_{delay}$ (ms)"); ax.set_ylabel(r"Lead time $\Delta T_{lead}$ (ms)")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, aspect=14); cb.solids.set_rasterized(False); cb.set_label("Peak excursion (dB)", fontsize=8); cb.ax.tick_params(labelsize=7); cb.outline.set_linewidth(0.6)
    agc = [next(r["peak"] for r in ctrl_get("heat_agc") if r["delay"] == d) for d in D]
    ax.text(0.0, 1.04, f"AGC: {min(agc):.2f} to {max(agc):.2f} dB at all latencies", transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
    tag(ax, "a")
    ax = axs[1]
    rows = [("Full twin", "full", 1.0), ("No residual net", "no_nn", 1.0), ("No online offset", "no_adapt_no_nn", 1.0), ("Full, 2\u00d7 device spread", "full", 2.0), ("Neural ODE twin", "no_phys", 1.0), ("Residual net, no offset", "no_adapt", 1.0)]
    vals = [next(r for r in ctrl_get("abl", name=n, spread=s)) for _, n, s in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.18, [min(v["pos"], 4) for v in vals], height=0.34, color=INK2, label="Overshoot")
    ax.barh(y - 0.18, [min(-v["neg"], 4) for v in vals], height=0.34, color="#b9b8b2", label="Undershoot")
    for yy, v in zip(y, vals):
        if -v["neg"] > 4: ax.text(4.08, yy - 0.18, f"{-v['neg']:.1f} (pump floor)", fontsize=7, va="center", color=INK2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7); ax.set_xlim(0, 6.2); ax.set_xlabel("Excursion, 50% drop (dB)")
    for xv in (next(r for r in ctrl_get("abl", name="agc", spread=1.0))["peak"], next(r for r in ctrl_get("abl", name="ff", spread=1.0))["peak"]):
        ax.axvline(xv, color=INK2, lw=0.8, ls=":")
    agc_pk = next(r for r in ctrl_get("abl", name="agc", spread=1.0))["peak"]; ff_pk = next(r for r in ctrl_get("abl", name="ff", spread=1.0))["peak"]
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.text(agc_pk + 0.06, len(rows) - 0.45, "AGC", fontsize=7, color=INK2, va="center"); ax.text(ff_pk - 0.06, len(rows) - 0.45, "FF", fontsize=7, color=INK2, va="center", ha="right")
    ax.legend(frameon=False, fontsize=LEG, loc="center right", bbox_to_anchor=(1.0, 0.62)); style(ax); ax.grid(False, axis="y"); tag(ax, "b")
    fig.tight_layout(pad=0.3, w_pad=1.2); save(fig, "fig13_robustness")
    NUM["control"] = {f"{r['group']}|{r.get('policy')}|{r.get('name')}|{r.get('drop')}|{r.get('kind')}|{r.get('band')}|{r.get('slew')}|{r.get('jitter')}|{r.get('delay')}|{r.get('lead')}|{r.get('spread')}|{r.get('N')}":
                      {k: r[k] for k in ("peak", "pos", "neg", "settle_ms", "over05_ms", "energy_mJ", "peak_p95", "wall_s")} for r in R}


if __name__ == "__main__":
    fig7(); fig8(); fig9(); fig13()
    NUM["convergence"] = json.load(open("sonuclar/convergence.json"))
    NUM["external"] = json.load(open("sonuclar/external.json"))
    json.dump(NUM, open("sonuclar/numbers_a.json", "w"), indent=1)
