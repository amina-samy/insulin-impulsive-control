"""
validate_uva_padova.py : independent validation on the ten adult virtual patients of simglucose
(Section VII-J, Table 10, Fig. 6 of the article).

Protocol
  1. Each adult is simulated for 2 days with the three meals of Section VII-A (60, 70, 55 g at 07:00, 12:00,
     19:00), under routine therapy: bolus = carbohydrate / CR, 10 min before each meal (CR from simglucose's
     Quest.csv), and under the same therapy with half the boluses. The patient's own basal rate (u2ss) is always
     delivered. These two traces are the data.
  2. Seven parameters of model (1) are fitted to the two traces by bounded least squares:
     kG, tau, p1, p2, n, a delay delta (0 to 45 min) applied to every injection, and a factor beta
     (kappa_j = beta * D_j, D_j in insulin units). The other parameters are those of Table 1, except the patient's
     own Gb and Ib (Ib converted from pmol/L to mU/L by 6.945).
  3. Four doses are designed on the fitted model as in Section VII-B (injection times 06:50, 11:50, 18:50, 23:00,
     shifted by delta in the model), with D_j <= 0.25 TDI and sum D_j <= 0.5 TDI (TDI from Quest.csv).
  4. The doses are applied, without any adaptation and at the clock times of the design (06:50, 11:50, 18:50, 23:00),
     to two days with unseen meals (45, 85, 40 g at 06:30, 12:30, 18:30). Indices are computed on day 2. References: no bolus (basal only) and the carbohydrate rule
     (carbohydrate / CR before each meal, nothing at bedtime).

Usage
    python validate_uva_padova.py                  all ten adults (about 15 to 25 min)
    python validate_uva_padova.py --patients 3     the first three only (quick check)
    python validate_uva_padova.py --no-figure      skip Fig. 6
Results are written to results_uva_padova.txt; simulations are cached in ./uva_cache (delete to recompute).

simglucose: install it WITHOUT its dependencies if pip refuses (its metadata pins gym==0.9.4, which does not
build on recent Python versions):   pip install --no-deps simglucose==0.2.11   (see the README). The numerical
code below only needs the patient model, so the missing gym is replaced by a stub.
"""
import argparse, os, sys, time, types, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize, Bounds, LinearConstraint
import bergman_impulsive as B

ap = argparse.ArgumentParser()
ap.add_argument("--patients", type=int, default=10)
ap.add_argument("--no-figure", action="store_true")
ap.add_argument("--outdir", default=None)
ARGS = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "uva_cache"); os.makedirs(CACHE, exist_ok=True)
LOG = open(os.path.join(HERE, os.environ.get("UVA_LOG", "results_uva_padova.txt")), "w", encoding="utf-8")


def out(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


# ----------------------------------------------------------------------------------------------------------
# simglucose import (the gym dependency is only needed by its reinforcement-learning environment)
# ----------------------------------------------------------------------------------------------------------
def load_simglucose():
    try:
        from simglucose.patient.t1dpatient import T1DPatient, Action
    except Exception:
        for nm in ("gym", "gym.envs", "gym.envs.registration", "gym.spaces", "gymnasium"):
            sys.modules.setdefault(nm, types.ModuleType(nm))
        sys.modules["gym.envs.registration"].register = lambda **k: None
        for k in [k for k in sys.modules if k.startswith("simglucose")]:
            del sys.modules[k]
        from simglucose.patient.t1dpatient import T1DPatient, Action
    import simglucose
    return T1DPatient, Action, os.path.join(os.path.dirname(simglucose.__file__), "params")


T1DPatient, Action, PARAMS = load_simglucose()
QUEST = pd.read_csv(os.path.join(PARAMS, "Quest.csv")).set_index("Name")
VPAT = pd.read_csv(os.path.join(PARAMS, "vpatient_params.csv")).set_index("Name")
NAMES = ["adult#%03d" % i for i in range(1, ARGS.patients + 1)]

FIT_MEALS = [(420, 60), (720, 70), (1140, 55)]
EVAL_MEALS = [(390, 45), (750, 85), (1110, 40)]
INJ = (410.0, 710.0, 1130.0, 1380.0)
LEAD = 10
IB_DIV = float(os.environ.get("UVA_IB_DIV", 6.945))      # pmol/L -> mU/L
EAT_RATE = 5.0                                        # g/min while eating


def two_days(m):
    return m + [(t + 1440, g) for t, g in m]


def simulate(name, meals, boluses, days=2):
    """Plasma glucose (mg/dL) every minute; meals eaten at EAT_RATE g/min, boluses given in one minute."""
    p = T1DPatient.withName(name)
    basal = p._params["u2ss"] * p._params["BW"] / 6000.0            # U/min
    n = int(days * 1440); G = np.empty(n); mt = {}; bt = {}
    for t, g in meals:
        k, rem = 0, g
        while rem > 1e-9:
            c = min(EAT_RATE, rem); mt[int(t) + k] = mt.get(int(t) + k, 0.0) + c; rem -= c; k += 1
    for t, u in boluses:
        bt[int(round(t))] = bt.get(int(round(t)), 0.0) + u
    for i in range(n):
        p.step(Action(CHO=mt.get(i, 0.0), insulin=basal + bt.get(i, 0.0)))
        G[i] = p.state[3] / p._params.Vg                               # plasma glucose (Gp / Vg)
    return G


def cached(name, tag, meals, boluses):
    f = os.path.join(CACHE, "%s_%s.npy" % (name.replace("#", ""), tag))
    if os.path.exists(f):
        return np.load(f)
    G = simulate(name, meals, boluses); np.save(f, G); return G


def routine(name, scale, meals, timing_lead=LEAD):
    cr = QUEST.loc[name, "CR"]
    return [(t + d * 1440 - timing_lead, scale * g / cr) for d in (0, 1) for t, g in meals]


# ----------------------------------------------------------------------------------------------------------
# Model (1) with the seven fitted parameters
# ----------------------------------------------------------------------------------------------------------
LB = np.array([1.0, 5.0, 0.003, 0.005, 0.01, 0.0, 0.1])
UB = np.array([20.0, 60.0, 0.1, 0.1, 0.2, 45.0, 30.0])
X0 = np.array([6.0, 20.0, 0.03, 0.02, 0.05, 10.0, 2.9])
XSCALE = np.array([1, 10, 0.01, 0.01, 0.01, 10, 1.0])
PARNAMES = ["kG", "tau", "p1", "p2", "n", "delta", "beta"]


def phys_for(name, th):
    P = dict(B.PHYS)
    P.update(Gb=float(VPAT.loc[name, "Gb"]), Ib=float(VPAT.loc[name, "Ib"]) / IB_DIV, kG=th[0], tau=th[1], p1=th[2], p2=th[3], n=th[4])
    return P


def model_glucose(name, th, meals, boluses, dt=5.0):
    """Glucose of the fitted model every dt minutes over two days (injections shifted by delta)."""
    delta, beta = th[5], th[6]
    inj = sorted(boluses)
    sc = B.Scenario(phys=phys_for(name, th), carbs=tuple(g for t, g in meals), meal_t=tuple(float(t) for t, g in meals),
                    inj_t=tuple(float(t + delta) for t, u in inj), period=2880.0)
    _, ts, Y = B.integrate([beta * u for t, u in inj], sc, days=1, dt=dt, rtol=1e-8, atol=1e-10)
    return Y[:, 0]


def residuals(th, name, data):
    r = []
    for key, scale in (("full", 1.0), ("half", 0.5)):
        Gm = model_glucose(name, th, two_days(FIT_MEALS), routine(name, scale, FIT_MEALS))
        sim = data[key][::5]
        r.append(Gm[:len(sim)] - sim)
    return np.concatenate(r)


def fit(name, data):
    best = None
    for d0 in (5.0, 20.0):
        x = X0.copy(); x[5] = d0
        r = least_squares(residuals, x, args=(name, data), bounds=(LB, UB), x_scale=XSCALE, diff_step=1e-3, max_nfev=60)
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(np.sqrt(np.mean(best.fun ** 2)))


def design(name, th):
    """Four doses (in insulin units) designed on the fitted model, as in Section VII-B."""
    tdi = QUEST.loc[name, "TDI"]; delta, beta = th[5], th[6]
    sc = B.Scenario(phys=phys_for(name, th), inj_t=tuple(t + delta for t in INJ))
    ub, tot = beta * 0.25 * tdi, beta * 0.5 * tdi
    fun = lambda k: B.cost(k, sc); jac = lambda k: B.gradient_forward(k, sc)
    best = None
    for x0 in ([7, 10, 5, 0.05], [2, 2, 2, 0.5], [ub / 2] * 3 + [0.0]):
        x0 = np.minimum(x0, ub)
        r = minimize(fun, x0, jac=jac, method="SLSQP", bounds=Bounds(0, ub),
                     constraints=[LinearConstraint(np.ones((1, 4)), -np.inf, tot)], options=dict(ftol=1e-10, maxiter=200))
        if best is None or r.fun < best.fun:
            best = r
    return best.x / beta


# ----------------------------------------------------------------------------------------------------------
def main():
    t0 = time.time(); rows = []; traces = {}
    out("Table 10 reconstruction: simglucose adults, protocol in the header of validate_uva_padova.py")
    out("patients:", ", ".join(NAMES))
    for nm in NAMES:
        data = dict(
            none=cached(nm, "none", two_days(EVAL_MEALS), []),
            full=cached(nm, "fitfull", two_days(FIT_MEALS), routine(nm, 1.0, FIT_MEALS)),
            half=cached(nm, "fithalf", two_days(FIT_MEALS), routine(nm, 0.5, FIT_MEALS)),
            rule=cached(nm, "rule", two_days(EVAL_MEALS), routine(nm, 1.0, EVAL_MEALS)))
        th, rmse = fit(nm, data)
        D = design(nm, th)
        times = INJ                                   # doses are applied at the design clock times, without correction
        tag = "clock_design_" + "_".join("%.3f" % d for d in D)
        Gd = cached(nm, tag, two_days(EVAL_MEALS), [(t + d * 1440, u) for d in (0, 1) for t, u in zip(times, D)])
        i_d, i_n, i_r = (B.indices(G[1440:]) for G in (Gd, data["none"], data["rule"]))
        i_d1, i_r1 = B.indices(Gd[:1440]), B.indices(data["rule"][:1440])
        rows.append(dict(name=nm, rmse=rmse, **{k: v for k, v in zip(PARNAMES, th)}, D1=D[0], D2=D[1], D3=D[2], D4=D[3],
                         TIR=i_d["TIR"], TAR=i_d["TAR"], TBR=i_d["TBR"], minG=i_d["nadir"], peak=i_d["peak"],
                         TIR_rule=i_r["TIR"], TAR_rule=i_r["TAR"], TBR_rule=i_r["TBR"], minG_rule=i_r["nadir"],
                         TIR_none=i_n["TIR"], TAR_none=i_n["TAR"], TBR_none=i_n["TBR"], minG_none=i_n["nadir"],
                         TIR_day1=i_d1["TIR"], TIR_rule_day1=i_r1["TIR"],
                         dose=D.sum(), dose_rule=sum(g / QUEST.loc[nm, "CR"] for t, g in EVAL_MEALS)))
        traces[nm] = (data["none"], data["rule"], Gd)
        out("%s  fit RMSE %5.1f  delta %4.1f  p1 %.4f  D = %s U  TIR design %5.1f  rule %5.1f  none %5.1f   [%d s]" %
            (nm, rmse, th[5], th[2], np.round(D, 2), i_d["TIR"], i_r["TIR"], i_n["TIR"], time.time() - t0))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, os.environ.get("UVA_LOG", "results_uva_padova.txt").replace(".txt", ".csv")), index=False)
    q = lambda v: "%.1f [%.1f, %.1f]" % (np.median(v), np.percentile(v, 25), np.percentile(v, 75))
    out("\nMedians and quartiles over the %d patients (day 2, unseen meals)" % len(df))
    out("                       TIR %                 TAR %     patients TBR>0   lowest G")
    for lab, s in (("no insulin (basal only)", "_none"), ("carbohydrate rule", "_rule"), ("model-based design", "")):
        out("  %-24s %-22s %-9.1f %d/%d              %.1f" % (lab, q(df["TIR" + s]), np.median(df["TAR" + s]),
            (df["TBR" + s] > 0).sum(), len(df), df["minG" + s].min()))
    diff = df.TIR - df.TIR_rule
    out("fitting RMSE (mg/dL): median %.1f (%.1f to %.1f); fitted p1 at its lower bound 0.003 in %d patients (range %.4f to %.4f)" %
        (df.rmse.median(), df.rmse.min(), df.rmse.max(), (df.p1 < 0.0031).sum(), df.p1.min(), df.p1.max()))
    out("design minus rule, TIR points: mean %.1f (min %.1f, max %.1f); design better in %d of %d" %
        (diff.mean(), diff.min(), diff.max(), (diff > 0).sum(), len(df)))
    out("daily total dose, design / rule: median ratio %.2f ; bedtime dose zero in %d of %d" %
        (np.median(df.dose / df.dose_rule), (df.D4 < 1e-6).sum(), len(df)))
    out("day 1 TIR medians: design %.1f, rule %.1f ; largest glucose peak under the design %.1f" %
        (df.TIR_day1.median(), df.TIR_rule_day1.median(), df.peak.max()))
    w = df[df.TBR > 0]
    for _, r in w.iterrows():
        out("hypoglycaemia under the design: %s TBR %.1f %% (lowest G %.1f)" % (r["name"], r.TBR, r.minG))
    out("total time: %d s" % (time.time() - t0))
    if not ARGS.no_figure:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        outdir = ARGS.outdir or os.path.join(HERE, "figures"); os.makedirs(outdir, exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        nm = df.loc[df.TIR.sub(df.TIR.median()).abs().idxmin(), "name"]; Gn, Gr, Gd = traces[nm]
        t = np.arange(1440, 2880) / 60 - 24
        for G, lab in ((Gn, "no insulin"), (Gr, "carbohydrate rule"), (Gd, "model-based design")):
            ax[0].plot(t, G[1440:], label=lab)
        ax[0].axhspan(70, 180, color="tab:green", alpha=0.10, lw=0)
        ax[0].set_xlabel("time of day 2 (h)"); ax[0].set_ylabel("G (mg/dL)"); ax[0].set_title("(a) " + nm + " (patient with the median TIR)", fontsize=9); ax[0].legend(fontsize=7)
        x = np.arange(len(df)); wd = 0.27
        for off, col, lab, c in ((-wd, "TIR_none", "no insulin", "tab:blue"), (0, "TIR_rule", "carbohydrate rule", "tab:orange"), (wd, "TIR", "model-based design", "tab:green")):
            ax[1].bar(x + off, df[col], wd, color=c, label=lab); ax[1].axhline(df[col].median(), color=c, lw=1, ls="--")
        ax[1].set_xticks(x); ax[1].set_xticklabels([n.replace("adult#", "") for n in df.name]); ax[1].set_xlabel("adult patient"); ax[1].set_ylabel("TIR on day 2 (%)")
        ax[1].set_title("(b) TIR per patient (dashed: medians)", fontsize=9); ax[1].legend(fontsize=7, loc="center right")
        fig.tight_layout()
        for ext in ("pdf", "eps"):
            fig.savefig(os.path.join(outdir, "fig6_uva_padova." + ext), bbox_inches="tight")
        out("figure written: fig6_uva_padova.pdf / .eps")


if __name__ == "__main__":
    main()
