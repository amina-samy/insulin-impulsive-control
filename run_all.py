"""
run_all.py : reproduces the numbers, tables and figures of Sections III-VII of the article
"Impulsive Optimal Control of Type 1 Diabetes: Extending the Bergman Model with Meal Absorption Dynamics"
(everything except the independent UVA/Padova validation of Section VII-J, which is in
validate_uva_padova.py).

Usage
-----
    python run_all.py                       full run (about 20-30 min), figures saved in ./figures
    python run_all.py --section 5 6         only the listed sections (numbers below)
    python run_all.py --list                list the sections
    python run_all.py --no-figures          skip the figures
    python run_all.py --show                also open the figure windows (needs a display)
    python run_all.py --outdir DIR          output folder of the figures (default ./figures)

The log of a full run is written to results.txt.

Sections (article reference in brackets)
  1  Optimal doses, KKT residual, gradient checks, multi-start, solvers (Sec. VII-B, Table 2, Remark VII.3)
  2  Nominal day: indices, peaks, doses per gram, units (Sec. VII-C, Tables 3 and 17)
  3  Dosing errors, skipped and delayed meals, hypoglycaemia weight (Sec. VII-H, Tables 7 and 8)
  4  Periodic regime, periodic gradient, Floquet multipliers (Sec. VII-D and VII-F, Table 4)
  5  Subcutaneous absorption delay (Sec. VII-E, Table 5, Fig. 2)
  6  Virtual population, N = 300 (Sec. VII-G, Table 6, Fig. 4)
  7  Four pulses against discretised infusion (Sec. VII-I, Table 9)
  8  Injection lead time and meal shifts (Sec. VII-K, Tables 11 and 12)
  9  Glucose-based rescue rule (Sec. VII-L, Table 13)
 10  Basal-insulin mismatch (Sec. VII-M, Table 14)
 11  Safety margin below the target (Sec. VII-N, Table 15)
 12  Dose size and unit conversion (Sec. VII-O, Table 16)
 13  The bedtime slot with an extra snack (Sec. VII-A)
"""
import argparse, os, sys, time, warnings
warnings.filterwarnings("ignore")

SECTIONS = {1: "optimal doses and solver checks", 2: "nominal day", 3: "stress tests",
            4: "periodic regime and Floquet multipliers", 5: "subcutaneous absorption delay",
            6: "virtual population", 7: "four pulses against infusion", 8: "injection timing",
            9: "rescue rule", 10: "basal mismatch", 11: "safety margin", 12: "dose size and units",
            13: "bedtime slot with a snack"}
ap = argparse.ArgumentParser(description="Reproduction of the results of the article")
ap.add_argument("--section", type=int, nargs="*", help="run only these sections")
ap.add_argument("--list", action="store_true", help="list the sections and exit")
ap.add_argument("--no-figures", action="store_true", help="do not draw the figures")
ap.add_argument("--show", action="store_true", help="open the figure windows")
ap.add_argument("--outdir", default=None, help="output folder of the figures")
ARGS = ap.parse_args()
if ARGS.list:
    for k, v in SECTIONS.items():
        print(k, v)
    sys.exit(0)
RUN = set(ARGS.section) if ARGS.section else set(SECTIONS)
FULL = RUN == set(SECTIONS)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-threaded linear algebra: same iterates from run to run
import numpy as np
import matplotlib
SHOW = ARGS.show
if not SHOW:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize, Bounds, LinearConstraint
from bergman_impulsive import *

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = ARGS.outdir or os.path.join(HERE, "figures")
if not ARGS.no_figures:
    os.makedirs(FIG, exist_ok=True)
LOGNAME = "results.txt" if FULL else "results_sections_" + "_".join(str(s) for s in sorted(RUN)) + ".txt"
LOG = open(os.path.join(HERE, LOGNAME), "w", encoding="utf-8")


def out(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def head(num, title):
    out("\n" + "=" * 90, f"\n{num}. {title}", "\n" + "=" * 90)


fmt = lambda d: {a: round(float(b), 1) for a, b in d.items()}
q5 = lambda v: np.percentile(v, [5, 25, 50, 75, 95]).round(1)
sc = NOMINAL
X0_START = [7.11, 10.72, 5.29, 0.05]
SIX_STARTS = [[7.11, 10.72, 5.29, 0.05], [0, 0, 0, 0], [30, 30, 30, 0], [20, 20, 20, 10], [5, 5, 5, 5], [1, 25, 1, 25]]
CARB = np.array(sc.carbs)

# The optimum is needed by almost every section.
kstar = optimise(X0_START, sc, method="SLSQP", maxiter=300).x
out("Optimal doses used by all sections: kappa* =", np.round(kstar, 4))

# =============================================================================================
if 1 in RUN:
    head(1, "OPTIMAL DOSES (SLSQP + exact gradient; checks: L-BFGS-B, trust-constr, Nelder-Mead, smoothing)")
    t0 = time.time()
    r = optimise(X0_START, sc, method="SLSQP", maxiter=300)
    g1 = gradient_forward(kstar); ga, _ = gradient_adjoint(kstar)
    out("kappa* =", np.round(kstar, 4), " sum =", round(kstar.sum(), 3), " (%.0f %% of kappa_tot)" % (100 * kstar.sum() / KTOT))
    out("J(kappa*) = %.4f   J(0) = %.4e   floor wI*Ib^2*T = %.3f   dose-dependent part = %.2f" %
        (cost(kstar), cost(np.zeros(4)), sc.w["wI"] * sc.phys["Ib"] ** 2 * T_DAY,
         cost(kstar) - sc.w["wI"] * sc.phys["Ib"] ** 2 * T_DAY))
    out("gradient (sensitivities)", np.round(g1, 4), "| gradient (adjoint)", np.round(ga, 4))
    out("KKT residual (gradient projected on [0, 30]) = %.1e" % kkt_residual(kstar, g1))
    for hs in (1e-3, 1e-4):
        fd = np.array([(cost(kstar + hs * e) - cost(kstar - hs * e)) / (2 * hs) for e in np.eye(4)])
        out("  centred finite differences, step %.0e: relative error (2-norm) = %.1e" % (hs, np.linalg.norm(fd - ga) / np.linalg.norm(fd)))
    # Hessian in the doses (finite differences of the exact gradient)
    hs = 1e-3
    H = np.array([(gradient_forward(kstar + hs * e) - gradient_forward(kstar - hs * e)) / (2 * hs) for e in np.eye(4)])
    H = 0.5 * (H + H.T)
    ev = np.linalg.eigvalsh(H[:3, :3])
    out("Hessian of J in the three pre-meal doses, eigenvalues:", np.round(ev, 0), " rho = %.2f, ratio max/rho = %.1e" % (sc.w["rho"], ev.max() / sc.w["rho"]))
    out("Multi-start: the six starting vectors x two solvers")
    for x0 in SIX_STARTS:
        row = []
        for m in ("L-BFGS-B", "SLSQP"):
            rr = optimise(x0, sc, method=m, maxiter=300); row.append(np.round(rr.x, 3))
        out("  start", x0, "->", row[0], row[1], " J=%.4f" % rr.fun)
    rng = np.random.default_rng(0)
    nits, finals, bad = [], [], 0
    for x0 in rng.uniform(0, 30, (60, 4)):
        rr = optimise(x0, sc, method="SLSQP", maxiter=300)
        ok = np.allclose(rr.x, kstar, atol=2e-3)
        bad += (not ok); nits.append(rr.nit); finals.append(rr.fun)
    out("60 random starts in [0,30]^4 (SLSQP, seed 0): %d converge to kappa*, %d do not ; iterations min %d, max %d ; max |J - J*| = %.1e" %
        (60 - bad, bad, min(nits), max(nits), np.max(np.abs(np.array(finals) - cost(kstar)))))
    out("\nTable 2 (top): other solvers on the same cost, start", X0_START)
    for name, mt, mi in (("SLSQP", "SLSQP", 300), ("L-BFGS-B", "L-BFGS-B", 300), ("trust-constr", "trust-constr", 500), ("Nelder-Mead", "Nelder-Mead", 2000)):
        rr = optimise(X0_START, sc, method=mt, maxiter=mi)
        cnt = (" (%d evaluations)" % rr.nfev) if name == "Nelder-Mead" else (" (%d iterations)" % rr.nit)
        out("  %-13s" % name, np.round(rr.x, 4), "J = %.5f" % rr.fun, cnt)
    r33 = minimize(lambda k: cost(k), [20, 20, 20, 20], jac=lambda k: gradient_forward(k), method="L-BFGS-B", bounds=Bounds(0, KMAX))
    out("  L-BFGS-B with scipy's default tolerances from (20, 20, 20, 20): %d iterations, J = %.5f (iteration counts depend on the start, the solver tolerances and the scipy version; the doses do not)" % (r33.nit, r33.fun))
    out("Table 2 (bottom): SLSQP on the cost with (x)_+ replaced by (x + sqrt(x^2 + eps^2))/2")
    for eps in (1.0, 0.2, 0.05):
        rr = optimise(X0_START, sc.with_w(eps=eps), method="SLSQP", maxiter=300)
        out("  eps = %-5s" % eps, np.round(rr.x, 4), "J = %.4f" % rr.fun)
    out("\nForward-backward sweep with relaxation omega: kappa <- proj_[0,30]( kappa - omega * grad / rho )")
    k = np.zeros(4); trace = []
    for it in range(8):
        k = np.clip(k - gradient_forward(k) / sc.w["rho"], 0, KMAX); trace.append(np.round(k[:3], 1).tolist())
    out("  omega = 1 (no relaxation), from kappa = 0, first 8 sweeps (three pre-meal doses):", trace)
    for omega in (1e-4, 2e-4):
        res = []
        for x0 in ([0, 0, 0, 0], [5, 5, 5, 5]):
            k = np.array(x0, float); Js = []
            for it in range(1500):
                k = np.clip(k - omega * gradient_forward(k) / sc.w["rho"], 0, KMAX)
                if it % 100 == 99:
                    Js.append(cost(k))
            res.append((x0, round(float(Js[0]), 1), round(float(Js[-1]), 1)))
        out("  omega = %g: (start, J after 100 sweeps, J after 1500 sweeps); J* = %.1f:" % (omega, cost(kstar)), res)
    out("time: %d s" % (time.time() - t0))

# =============================================================================================
if 2 in RUN:
    head(2, "NOMINAL DAY (0.1 min grid)")
    base0 = day_indices(np.zeros(4)); carb = day_indices([6, 7, 5.5, 0]); opt = day_indices(kstar)
    out("no bolus       ", fmt(base0)); out("carbohydrate rule", fmt(carb)); out("kappa*          ", fmt(opt))
    ts, Y = trajectory(kstar, sc); ts0, Y0 = trajectory(np.zeros(4), sc)
    G = Y[:, 0]; X = Y[:, 1]
    out("total time with G > 180 under kappa*: %.1f min ; max %.2f ; min %.2f" % ((G > 180).sum() * 0.1, G.max(), G.min()))
    out("G peaks under kappa*:", [round(G[(ts > t) & (ts < t + 200)].max(), 1) for t in sc.meal_t],
        " without bolus:", [round(Y0[:, 0][(ts0 > t) & (ts0 < t + 200)].max(), 1) for t in sc.meal_t])
    out("X peaks:", [round(X[(ts > t) & (ts < t + 250)].max(), 4) for t in sc.inj_t[:3]],
        " theoretical delay ln(n/p2)/(n-p2) = %.1f min" % (np.log(sc.phys["n"] / sc.phys["p2"]) / (sc.phys["n"] - sc.phys["p2"])))
    out("m peaks:", [round(Y[:, 3][(ts > t) & (ts < t + 200)].max(), 2) for t in sc.meal_t])
    out("Table 3, doses per gram of carbohydrate:", [round(k / c, 3) for k, c in zip(kstar[:3], CARB)])
    out("Doses in insulin units (D = 15 kappa V_I k_e / (1000 n), V_I = 8.4 L, k_e = 0.138 /min):", np.round(doses_in_units(kstar[:3]), 2), "total %.2f U" % doses_in_units(kstar[:3]).sum())

# =============================================================================================
if 3 in RUN:
    head(3, "DOSING ERRORS, SKIPPED OR DELAYED MEALS, p3 MULTIPLIED")
    out("Table 7 (pre-meal doses multiplied by f):")
    for f in (1, 2, 3, 4, 5, 6, 8):
        k = kstar.copy(); k[:3] *= f; out("  f =", f, fmt(day_indices(k)))
    out("Table 8:")
    scen = {"Nominal": {}, "Breakfast skipped": dict(carbs=(0, 70, 55)), "Lunch skipped": dict(carbs=(60, 0, 55)),
            "Dinner skipped": dict(carbs=(60, 70, 0)), "All meals skipped": dict(carbs=(0, 0, 0)),
            "All meals delayed by 90 min": dict(meal_t=tuple(t + 90 for t in sc.meal_t))}
    for name, kw in scen.items():
        out("  " + name.ljust(28), fmt(day_indices(kstar, Scenario(**kw))))
    for mu in (1, 2, 3, 4):
        out("  p3 x", mu, fmt(day_indices(kstar, sc.with_phys(p3=sc.phys["p3"] * mu))))
    rw = optimise([7, 10, 5, 0], sc.with_w(wl=0.0), method="SLSQP", maxiter=300)
    out("optimum with w_hypo = 0:", np.round(rw.x, 3), "(identical: the hypoglycaemia term is inactive)")

# =============================================================================================
if 4 in RUN:
    head(4, "PERIODIC REGIME: ORBIT, PERIODIC COST, PERIODIC GRADIENT, FLOQUET MULTIPLIERS")
    y0 = periodic_orbit(kstar, sc); basal = basal_state(sc)
    out("Y0 on the orbit:", np.round(y0, 4), "| l1 distance to the basal state: %.3f" % np.abs(y0 - basal).sum(), "| G0 - Gb = %.3f" % (y0[0] - basal[0]))
    Jd, Jp = cost(kstar, sc), cost_periodic(kstar, sc)
    out("one-day J = %.6f ; periodic J = %.6f ; relative difference = %.1e" % (Jd, Jp, abs(Jp - Jd) / Jd))
    gd = gradient_adjoint(kstar, sc)[0]
    out("one-day gradient   :", np.round(gd, 4))
    gper = gradient_periodic(kstar, sc); out("periodic gradient  :", np.round(gper, 4))
    hs = 1e-4
    fdp = np.array([(cost_periodic(kstar + hs * e, sc) - cost_periodic(kstar - hs * e, sc)) / (2 * hs) if i < 3
                    else (cost_periodic(kstar + hs * e, sc) - cost_periodic(kstar, sc)) / hs for i, e in enumerate(np.eye(4))])
    out("periodic gradient by finite differences:", np.round(fdp, 4))
    out("relative difference of the bedtime component, one-day vs periodic: %.1f %%" % (100 * abs(gper[3] - gd[3]) / abs(gper[3])))
    P = sc.phys; nu = min(P["p1"], P["p2"], P["n"], 1 / P["tau"]); Ts = sc.period
    _, ts_f, Yf = integrate(kstar, sc, y0=y0, dt=0.1)
    intX = np.trapezoid(Yf[:, 1], ts_f)
    out("Floquet (T=1440): mu_X=%.2e mu_I=%.2e mu_m=%.2e mu_G=%.2e (int X = %.3f) ; nu = %.5f" %
        (np.exp(-P["p2"] * Ts), np.exp(-P["n"] * Ts), np.exp(-Ts / P["tau"]), np.exp(-(P["p1"] * Ts + intX)), intX, nu))
    out("Table 4: numerical check of the variational equation on a short period Tp = 240 min, kappa = 12 at t = 20, meal 60 g at t = 30")
    Tp = 240.0
    scf = Scenario(carbs=(60.0,), meal_t=(30.0,), inj_t=(20.0,), period=Tp)
    kf = [12.0]; yf = periodic_orbit(kf, scf, n_iter=8)
    Psi, intXf = monodromy(kf, scf, Tp, yf)
    ev = np.sort(np.linalg.eigvals(Psi).real)
    cf = {"mu_G": np.exp(-(P["p1"] * Tp + intXf)), "mu_X": np.exp(-P["p2"] * Tp), "mu_I": np.exp(-P["n"] * Tp), "mu_m": np.exp(-Tp / P["tau"])}
    for key, val in cf.items():
        num = ev[np.argmin(np.abs(ev - val))]
        out("  %s  closed form %.4e  numerical %.4e  relative error %.1e" % (key, val, num, abs(num - val) / val))
    _, tt, YY = integrate(kf, scf, days=8, dt=0.1)
    npp = int(round(Tp / 0.1))
    out("  max |G(t) - G(t - Tp)| between the last two periods: %.2e mg/dL ; spr(Psi) = %.4e (mu_X = %.4e)" %
        (np.abs(YY[-npp:, 0] - YY[-2 * npp:-npp, 0]).max(), np.max(np.abs(np.linalg.eigvals(Psi))), cf["mu_X"]))
    out("\nSection VII-F: convergence to the periodic orbit from three initial states, three days")
    ts_r, Yr = trajectory(kstar, sc, days=3, y0=y0, dt=1.0)
    inits = {"high glucose": [250, 0, P["Ib"], 0], "low glucose, high insulin": [60, 0.02, 25, 0], "meal in the gut": [P["Gb"], 0, P["Ib"], 15]}
    Cemp = 0
    for nm, yi in inits.items():
        _, Ya = trajectory(kstar, sc, days=3, y0=yi, dt=1.0)
        d = np.abs(Ya - Yr).sum(1); rel = np.maximum(d / d[0], 1e-17); i_floor = int(np.argmax(rel < 1e-9))
        Cemp = max(Cemp, np.max((d / d[0] * np.exp(nu * ts_r))[:i_floor]))
        out("  %-26s relative distance after 24 h: %.1e ; after 72 h: %.1e" % (nm, rel[1440 if len(rel) > 1440 else -1], rel[-1]))
    out("  empirical constant C = %.1f (before the numerical floor 1e-9)" % np.ceil(Cemp))

# =============================================================================================
if 5 in RUN:
    head(5, "SUBCUTANEOUS ABSORPTION DELAY (Table 5, Fig. 2): doses kappa* fixed, depot model (26)")
    for t12, lab in ((0.7, "instantaneous (0.7 min)"), (34.7, "rapid-acting"), (86.6, "regular")):
        d = day_indices(kstar, Scenario(ka=np.log(2) / t12))
        out("  t1/2 = %5.1f min  %-24s TIR %.2f  TAR %.2f  TBR %.2f  max G %.1f" % (t12, lab, d["TIR"], d["TAR"], d["TBR"], d["peak"]))
    d = day_indices(kstar, Scenario(ka=np.log(2) / 0.001))
    out("  t1/2 = 0.001 min (limit ka -> infinity)    TIR %.2f  TAR %.2f  TBR %.2f  max G %.2f  (Table 17: 99.6 / 0.4 / 0.0 / 180.1)" % (d["TIR"], d["TAR"], d["TBR"], d["peak"]))
    d = day_indices(kstar, Scenario(ka=np.log(2) / 35.0))
    out("  t1/2 = 35 min (Fig. 2)                     TIR %.2f  TAR %.2f  TBR %.2f  max G %.2f" % (d["TIR"], d["TAR"], d["TBR"], d["peak"]))

# =============================================================================================
if 6 in RUN:
    head(6, "VIRTUAL POPULATION (N = 300, day 3, fixed doses kappa*)")
    pops = {}
    for seed in range(6):
        pp = population(kstar, N=300, seed=seed); pops[seed] = pp
        out("seed", seed, "TIR", q5(pp["TIR"]), "| TAR", q5(pp["TAR"]), "| TBR", q5(pp["TBR"]),
            "| min TIR %.1f | max TBR %.2f | patients with TBR>0: %d" % (pp["TIR"].min(), pp["TBR"].max(), (pp["TBR"] > 0).sum()))
    pp = pops[0]
    band = np.percentile(pp["G"], [5, 25, 50, 75, 95], axis=1)
    out("5-95 band: max %.1f ; min %.1f mg/dL" % (band[4].max(), band[0].min()))

# =============================================================================================
if 7 in RUN:
    head(7, "FOUR PULSES AGAINST DISCRETISED INFUSION (Table 9)")
    floor = sc.w["wI"] * sc.phys["Ib"] ** 2 * T_DAY
    out("four pulses: J = %.2f, dose-dependent part %.2f, sum %.1f, %s, price of doses %.2f, integral part %.2f" %
        (cost(kstar), cost(kstar) - floor, kstar.sum(), fmt(day_indices(kstar)), 0.5 * sc.w["rho"] * np.sum(kstar ** 2),
         cost(kstar) - 0.5 * sc.w["rho"] * np.sum(kstar ** 2)))
    for delta in (30, 10):
        grid = tuple(float(delta * k) for k in range(int(T_DAY // delta)))
        sc_i = Scenario(inj_t=grid)
        best = None
        t0 = time.time()
        starts = []
        x_b = np.zeros(len(grid))                                   # start: kappa* placed on the nearest slots
        for t_inj, k in zip(sc.inj_t, kstar):
            x_b[int(np.argmin(np.abs(np.array(grid) - t_inj)))] += k
        starts.append(x_b)
        for x0 in starts:
            rr = optimise(x0, sc_i, method="L-BFGS-B", maxiter=300, grad="adjoint")
            if best is None or rr.fun < best.fun:
                best = rr
        k = best.x; d = day_indices(k, sc_i)
        price = 0.5 * sc.w["rho"] * np.sum(k ** 2)
        act = np.where(k > 1e-3)[0]
        out("Delta = %d min (%d slots): J = %.2f, J - floor = %.2f, sum = %.1f, TIR %.1f, min G %.1f ; price %.2f, integral part %.2f ; %d active slots ; largest dose %.2f ; time %d s" %
            (delta, len(grid), best.fun, best.fun - floor, k.sum(), d["TIR"], d["nadir"], price, best.fun - price, len(act), k.max(), time.time() - t0))
        per_meal = []
        for th in sc.meal_t:
            sel = [i for i in act if th - 60 <= grid[i] <= th + 60]
            per_meal.append(round(float(sum(k[i] for i in sel)), 2))
        out("   injection slots used (minutes relative to the nearest meal start):",
            sorted({int(round(grid[i] - min(sc.meal_t, key=lambda th: abs(grid[i] - th)))) for i in act}),
            "; sum of the doses within 60 min of each meal:", per_meal, "; bedtime dose:", round(float(k[int(np.argmin(np.abs(np.array(grid) - 1380)))]), 3))
        out("   relative cost difference with the four pulses: %.2f %% ; share of the dose-dependent part: %.1f %%" %
            (100 * (cost(kstar) - best.fun) / cost(kstar), 100 * (cost(kstar) - best.fun) / (cost(kstar) - floor)))

# =============================================================================================
if 8 in RUN:
    head(8, "INJECTION LEAD TIME AND MEAL SHIFTS (Tables 11 and 12)")

    def lead_sc(lead, shift=0.0):
        th = np.array(sc.meal_t) + shift
        return Scenario(meal_t=tuple(th), inj_t=(th[0] - lead, th[1] - lead, th[2] - lead, 1380.0))
    out("Table 11: lead time of the three pre-meal injections, doses kappa* (designed for 10 min)")
    for lead in (0, 10, 20, 30, 45, 60):
        out("  lead %2d min" % lead, fmt(day_indices(kstar, lead_sc(lead))))
    out("Table 12: meals shifted by Delta; injections at the clock times, or following the meals (10 min before)")
    for dl in (-90, -60, -30, 30, 60, 90):
        out("  Delta = %4d" % dl, "clock times", fmt(day_indices(kstar, Scenario(meal_t=tuple(t + dl for t in sc.meal_t)))),
            "| following the meals", fmt(day_indices(kstar, lead_sc(10, dl))))
    out("Virtual population with meal-time jitter uniform on +-60 min (seed 0, 3 days, day 3)")
    pc = population(kstar, N=300, seed=0, jit=60.0)
    pf = population(kstar, N=300, seed=0, jit=60.0, follow_meals=True)
    for nm, pp in (("injections at clock times", pc), ("injections following the meals", pf)):
        out("  %-32s patients with TBR>0: %3d ; max TBR %.1f ; 5th percentile of min G %.1f ; median TIR %.1f" %
            (nm, (pp["TBR"] > 0).sum(), pp["TBR"].max(), np.percentile(pp["minG"], 5), np.median(pp["TIR"])))

# =============================================================================================
if 9 in RUN:
    head(9, "GLUCOSE-BASED RESCUE RULE (Table 13): 15 g when G < 80 mg/dL, at most once every 30 min")
    scen = {"Nominal": {}, "Lunch skipped": dict(carbs=(60, 0, 55)), "All meals skipped": dict(carbs=(0, 0, 0)),
            "All meals delayed by 90 min": dict(meal_t=tuple(t + 90 for t in sc.meal_t))}
    for name, kw in scen.items():
        s = Scenario(**kw)
        d0 = day_indices(kstar, s)
        tt, YY, rs = day_with_rescue(kstar, s); d1 = indices(YY[:, 0])
        out("  %-28s no rule: TAR %.1f TBR %.1f min G %.1f | with rule: TAR %.1f TBR %.1f min G %.1f [%d rescues]" %
            (name, d0["TAR"], d0["TBR"], d0["nadir"], d1["TAR"], d1["TBR"], d1["nadir"], len(rs)))
    k4 = kstar.copy(); k4[:3] *= 4
    d0 = day_indices(k4); tt, YY, rs = day_with_rescue(k4, sc); d1 = indices(YY[:, 0])
    out("  %-28s no rule: TAR %.1f TBR %.1f min G %.1f | with rule: TAR %.1f TBR %.1f min G %.1f [%d rescues]" %
        ("Doses multiplied by 4", d0["TAR"], d0["TBR"], d0["nadir"], d1["TAR"], d1["TBR"], d1["nadir"], len(rs)))
    out("Threshold sensitivity on the nominal day:")
    for thr in (90.0, 70.0):
        tt, YY, rs = day_with_rescue(kstar, sc, threshold=thr); d1 = indices(YY[:, 0])
        out("  threshold %.0f: TIR %.1f TBR %.1f min G %.1f [%d rescues]" % (thr, d1["TIR"], d1["TBR"], d1["nadir"], len(rs)))
    out("Virtual population, meal times jittered by +-60 min, injections at clock times (seed 0):")
    pc = population(kstar, N=300, seed=0, jit=60.0)
    pr = population(kstar, N=300, seed=0, jit=60.0, rescue=True)
    out("  without rule: patients with TBR>0: %d, median TAR %.1f ; with rule: patients with TBR>0: %d, median TAR %.1f" %
        ((pc["TBR"] > 0).sum(), np.median(pc["TAR"]), (pr["TBR"] > 0).sum(), np.median(pr["TAR"])))

# =============================================================================================
if 10 in RUN:
    head(10, "BASAL-INSULIN MISMATCH (Table 14): fasting plasma insulin Ib + delta, nominal doses")
    for dl in (-2, -1, -0.5, 0, 0.5, 1, 2):
        s = Scenario(delta=dl); d = day_indices(kstar, s)
        out("  delta = %5.1f  fasting G = %6.1f  TIR %5.1f  TAR %5.1f  TBR %5.1f  min G %5.1f" %
            (dl, s.initial_state()[0], d["TIR"], d["TAR"], d["TBR"], d["nadir"]))

# =============================================================================================
if 11 in RUN:
    head(11, "SAFETY MARGIN BELOW THE TARGET (Table 15): design target Gdesign, N = 300, meal loads +-25 %")
    pp = population(kstar, N=300, seed=0)
    out("Nominal doses on the population: %d of 300 patients go above 180 mg/dL at some time" % (pp["TAR"] > 0).sum())
    for Gd in (180.0, 170.0, 160.0, 150.0, 140.0):
        s = sc.with_w(Gu=Gd)
        rr = optimise([7, 10, 5, 0.5], s, method="SLSQP", maxiter=300)
        k = rr.x
        pp = population(k, N=300, seed=0)
        dn = day_indices(k, sc)
        out("  Gdesign %3.0f: doses %s total %.1f | nominal peak %.1f | TAR median %.1f, 95th %.1f | patients with TBR %3d | max TBR %.1f" %
            (Gd, np.round(k, 3), k.sum(), dn["peak"], np.median(pp["TAR"]), np.percentile(pp["TAR"], 95), (pp["TBR"] > 0).sum(), pp["TBR"].max()))

# =============================================================================================
if 12 in RUN:
    head(12, "DOSE SIZE AND UNIT CONVERSION (Table 16): re-optimisation when p1 is divided by 1, 2, 4, 8")
    out("Conversion: D = 15 kappa V_I k_e / (1000 n), V_I = 8.4 L, k_e = 0.138 /min")
    for div in (1, 2, 4, 8):
        s = sc.with_phys(p1=sc.phys["p1"] / div)
        nb = day_indices(np.zeros(4), s)
        rr = optimise([7, 10, 5, 0.5], s, method="SLSQP", maxiter=300)
        d = day_indices(rr.x, s)
        D = doses_in_units(rr.x[:3]); icr = CARB / D
        nu = min(s.phys["p1"], s.phys["p2"], s.phys["n"], 1 / s.phys["tau"])
        out("  p1/%d: no bolus TIR %.1f peak %.0f | kappa* %s (bedtime %.3f) | D %s U (sum %.2f) | ICR %s g/U | TIR with kappa* %.2f | nu = %.4f, exp(-nu T) = %.1e" %
            (div, nb["TIR"], nb["peak"], np.round(rr.x[:3], 1), rr.x[3], np.round(D, 2), D.sum(), np.round(icr), d["TIR"], nu, np.exp(-nu * T_DAY)))
    out("  sum of the converted doses for p1/8 per kg (70 kg): see D sum above / 70")

# =============================================================================================
if 13 in RUN:
    head(13, "BEDTIME SLOT WITH AN EXTRA SNACK AT 23:10 (Section VII-A)")
    out("Nominal day: kappa_4* =", round(float(kstar[3]), 4), "; gradient at the bound:", np.round(gradient_forward(kstar), 4)[3])
    for g in (30, 45):
        s = Scenario(carbs=(60, 70, 55, g), meal_t=(420, 720, 1140, 1390))
        rr = optimise([7.11, 10.72, 5.29, 1.0], s, method="SLSQP", maxiter=300)
        out("  extra snack %d g at 23:10: kappa* = %s ; J = %.3f" % (g, np.round(rr.x, 4), rr.fun))
    out("Re-optimised variants of the paper: kappa_4* in every re-optimised case")
    for Gd in (170.0, 160.0, 150.0, 140.0):
        rr = optimise([7, 10, 5, 0.5], sc.with_w(Gu=Gd), method="SLSQP", maxiter=300)
        out("  Gdesign %3.0f (Table 15): kappa_4* = %.4f" % (Gd, rr.x[3]))
    for div in (2, 4, 8):
        rr = optimise([7, 10, 5, 0.5], sc.with_phys(p1=sc.phys["p1"] / div), method="SLSQP", maxiter=300)
        out("  p1/%d (Table 16): kappa_4* = %.4f" % (div, rr.x[3]))

# =============================================================================================
# FIGURES
# =============================================================================================
if not ARGS.no_figures and (FULL or ARGS.section is None or {2, 4, 5, 6, 3} & RUN):
    import make_figures as FG
    FG.draw_all(kstar, FIG, SHOW, out, only=None if FULL else RUN)
if SHOW:
    plt.show()
out("\nDone.")
