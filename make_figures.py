"""
make_figures.py : figures of the article (called by run_all.py).

Files written in the output folder (PDF and EPS):
  fig1_nominal_day        nominal day: (a) glucose, (b) plasma insulin, (c) remote insulin action, (d) meal appearance rate
  fig2_depot              effect of the subcutaneous absorption delay (Table 5)
  fig3_convergence        convergence to the periodic orbit from three initial states (Section VII-F)
  fig4_population         glucose of the 300 virtual patients, day 3 (Table 6)
  fig5_stress             skipped and delayed meals, dosing errors (Tables 7 and 8)
  fig6_uva_padova         produced by validate_uva_padova.py (Table 10)
The numbering follows the figures of the article; the plotting style is not claimed to be identical to the
published figures, only the underlying numbers.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from bergman_impulsive import *

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 100})


def _save(fig, outdir, name, show, out):
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), bbox_inches="tight")
    out(f"figure written: {name}.pdf / .eps")
    if not show:
        plt.close(fig)


def _hours(ax):
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 4)); ax.set_xlabel("time of day (h)")


def _meal_marks(ax, sc=NOMINAL):
    for t in sc.meal_t:
        ax.axvline(t / 60, color="tab:orange", lw=0.8, ls=":")
    for t in sc.inj_t:
        ax.axvline(t / 60, color="tab:red", lw=0.8, ls="--", alpha=0.6)


def _band(ax):
    ax.axhspan(70, 180, color="tab:green", alpha=0.10, lw=0)


def draw_all(kstar, outdir, show, out, only=None):
    want = lambda s: only is None or s in only
    sc = NOMINAL
    P = sc.phys
    if want(2):                                                   # Fig. 1
        ts, Y = trajectory(kstar, sc)
        ts0, Y0 = trajectory(np.zeros(4), sc)
        fig, ax = plt.subplots(2, 2, figsize=(9, 6))
        for a, col, lab in ((ax[0, 0], 0, "G (mg/dL)"), (ax[0, 1], 2, "I (mU/L)"), (ax[1, 0], 1, r"X (min$^{-1}$)"), (ax[1, 1], 3, "m (mg/dL/min)")):
            a.plot(ts0 / 60, Y0[:, col], "--", color="grey", label="no bolus"); a.plot(ts / 60, Y[:, col], color="tab:blue", label=r"$\kappa^*$")
            a.set_ylabel(lab); _hours(a); _meal_marks(a)
        _band(ax[0, 0]); ax[0, 0].legend(fontsize=7)
        for a, l in zip(ax.ravel(), "abcd"):
            a.set_title("(%s)" % l, loc="left", fontsize=9)
        fig.tight_layout(); _save(fig, outdir, "fig1_nominal_day", show, out)
    if want(5):                                                   # Fig. 2
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        t, Yj = trajectory(kstar, sc); t2, Yd = trajectory(kstar, Scenario(ka=np.log(2) / 35.0))
        for a, col, lab in ((ax[0], 0, "G (mg/dL)"), (ax[1], 2, "I (mU/L)")):
            a.plot(t / 60, Yj[:, col], color="k", label="instantaneous jump"); a.plot(t2 / 60, Yd[:, col], color="tab:red", label=r"depot, $t_{1/2}=35$ min")
            a.set_ylabel(lab); _hours(a); _meal_marks(a)
        _band(ax[0]); ax[0].legend(fontsize=7)
        for a, l in zip(ax, "ab"):
            a.set_title("(%s)" % l, loc="left", fontsize=9)
        fig.tight_layout(); _save(fig, outdir, "fig2_depot", show, out)
    if want(4):                                                   # Fig. 3
        y0 = periodic_orbit(kstar, sc); nu = min(P["p1"], P["p2"], P["n"], 1 / P["tau"])
        ts_r, Yr = trajectory(kstar, sc, days=3, y0=y0, dt=1.0)
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
        inits = {"high glucose": [250, 0, P["Ib"], 0], "low glucose, high insulin": [60, 0.02, 25, 0], "meal in the gut": [P["Gb"], 0, P["Ib"], 15]}
        dmax = 0
        for nm, yi in inits.items():
            _, Ya = trajectory(kstar, sc, days=3, y0=yi, dt=1.0)
            ax[0].plot(ts_r / 60, Ya[:, 0], label=nm); ax[1].plot(Ya[:, 1], Ya[:, 0], label=nm)
            d = np.abs(Ya - Yr).sum(1); ax[2].semilogy(ts_r / 60, np.maximum(d / d[0], 1e-17), label=nm)
        ax[0].plot(ts_r / 60, Yr[:, 0], "k--"); ax[1].plot(Yr[:, 1], Yr[:, 0], "k--")
        ax[2].semilogy(ts_r / 60, np.exp(-nu * ts_r), "k:", label=r"$e^{-\nu t}$"); ax[2].semilogy(ts_r / 60, 22 * np.exp(-nu * ts_r), "k-.", label=r"$Ce^{-\nu t}$, C=22")
        ax[0].set_xlabel("time (h)"); ax[0].set_ylabel("G (mg/dL)"); ax[0].legend(fontsize=7)
        ax[1].set_xlabel("X"); ax[1].set_ylabel("G (mg/dL)")
        ax[2].set_xlabel("time (h)"); ax[2].set_ylabel("relative distance to the orbit"); ax[2].set_ylim(1e-17, 1e3); ax[2].legend(fontsize=7)
        for a, l in zip(ax, "abc"):
            a.set_title("(%s)" % l, loc="left", fontsize=9)
        fig.tight_layout(); _save(fig, outdir, "fig3_convergence", show, out)
    if want(6):                                                   # Fig. 4
        pp = population(kstar, N=300, seed=0)
        q = np.percentile(pp["G"], [5, 25, 50, 75, 95], axis=1)
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.fill_between(pp["t"] / 60, q[0], q[4], alpha=0.2, label="5th to 95th percentile")
        ax.fill_between(pp["t"] / 60, q[1], q[3], alpha=0.35, label="25th to 75th percentile")
        ax.plot(pp["t"] / 60, q[2], "k", label="median")
        ax.axhline(180, color="k", lw=0.6); ax.axhline(70, color="k", lw=0.6)
        ax.set_ylabel("G (mg/dL)"); ax.legend(); _hours(ax); _meal_marks(ax)
        fig.tight_layout(); _save(fig, outdir, "fig4_population", show, out)
    if want(3):                                                   # Fig. 5
        fig, ax = plt.subplots(2, 2, figsize=(9.5, 6.5))
        cases = [("Lunch skipped", dict(carbs=(60, 0, 55)), ax[0, 0]), ("All meals delayed by 90 min", dict(meal_t=tuple(t + 90 for t in sc.meal_t)), ax[0, 1])]
        for nm, kw, a in cases:
            t, Yn = trajectory(kstar, sc); t1, Yc = trajectory(kstar, Scenario(**kw))
            a.plot(t / 60, Yn[:, 0], color="grey", label="nominal"); a.plot(t1 / 60, Yc[:, 0], color="tab:red", label=nm)
            a.axhline(70, color="k", lw=0.6, ls=":"); _band(a); a.set_ylabel("G (mg/dL)"); a.legend(fontsize=7); _hours(a)
        a = ax[1, 0]
        mus = np.linspace(1, 5, 17)
        for f, c in ((0.75, "tab:blue"), (1.0, "k"), (1.25, "tab:red")):
            mins = []
            for mu in mus:
                s = Scenario(carbs=tuple(f * g for g in sc.carbs)).with_phys(p3=P["p3"] * mu)
                mins.append(day_indices(kstar, s, dt=0.5)["nadir"])
            a.plot(mus, mins, color=c, label="meals x %.2f" % f)
        a.axhline(70, color="k", lw=0.6, ls=":"); a.set_xlabel(r"insulin-action multiplier $\mu$ ($p_3\to\mu p_3$)"); a.set_ylabel("min G (mg/dL)"); a.legend(fontsize=7)
        a = ax[1, 1]
        names = ["nominal", "breakfast skipped", "lunch skipped", "dinner skipped", "all skipped", "delayed 90 min"]
        kws = [{}, dict(carbs=(0, 70, 55)), dict(carbs=(60, 0, 55)), dict(carbs=(60, 70, 0)), dict(carbs=(0, 0, 0)), dict(meal_t=tuple(t + 90 for t in sc.meal_t))]
        vals = [day_indices(kstar, Scenario(**kw), dt=0.5)["nadir"] for kw in kws]
        a.bar(range(6), vals, color="tab:blue"); a.axhline(70, color="k", lw=0.8, ls=":"); a.axhline(54, color="k", lw=0.8, ls="-.")
        a.set_xticks(range(6)); a.set_xticklabels(names, rotation=30, ha="right", fontsize=7); a.set_ylabel("min G (mg/dL)")
        for a, l in zip(ax.ravel(), "abcd"):
            a.set_title("(%s)" % l, loc="left", fontsize=9)
        fig.tight_layout(); _save(fig, outdir, "fig5_stress", show, out)
