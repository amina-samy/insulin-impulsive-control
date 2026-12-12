"""
bergman_impulsive.py
====================
Four-compartment Bergman model (G, X, I, m) with impulsive insulin injections: cost, exact
adjoint gradient, periodic orbit, Floquet multipliers, clinical indices, virtual population,
and the extensions used in Section VII of the article (subcutaneous depot, glucose-triggered
rescue rule, basal-insulin mismatch, discretised infusion).

Units: G [mg/dL], X [1/min], I [mU/L], m [mg/dL/min], time [min].

Equations between two injections:
    G' = -p1 (G - Gb) - X G + m
    X' = -p2 X + p3 (I - Ib)
    I' = -n (I - Ib)
    m' = -m/tau + h(t),   h = sum of meals  A_q / tau^2 exp(-(t - theta_q) / tau) 1_[theta_q, theta_q + Tm)
Jump at t_j:  I(t_j+) = I(t_j-) + kappa_j.
Cost:  J = int_0^T [ wh (G - Gu)_+^2 + wl (Gl - G)_+^2 + wI I^2 ] dt + (rho/2) sum kappa_j^2.

Optional extensions (all off by default, so that the default scenario is the article's model):
    Scenario.ka     first-order subcutaneous depot, Eq. (26):  I' = -n (I - Ib) + ka S,  S' = -ka S,
                    and a dose is added to S instead of I.
    Scenario.delta  basal-insulin mismatch: fasting plasma insulin is Ib + delta (Section VII-M).
    w['eps']        smoothing of (x)_+ by (x + sqrt(x^2 + eps^2)) / 2 (Table 2, bottom).
"""
import warnings
from dataclasses import dataclass, field, replace
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, Bounds, LinearConstraint

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------------
# 1. Parameters (Table 1 of the article)
# ----------------------------------------------------------------------------------------
PHYS = dict(p1=0.03082, p2=0.02093, p3=1.593e-4, n=0.05, Gb=92.0, Ib=7.3,
            tau=20.0, Tm=180.0, kG=6.0)
WEIGHTS = dict(wh=2.0, wl=8.0, wI=0.002, rho=0.02, Gu=180.0, Gl=70.0, eps=0.0)
KMAX, KTOT = 30.0, 90.0          # largest single dose, largest daily total [mU/L]
T_DAY = 1440.0


@dataclass(frozen=True)
class Scenario:
    """One patient and one day: parameters, meals (grams of carbohydrate) and injection times."""
    phys: dict = field(default_factory=lambda: dict(PHYS))
    carbs: tuple = (60.0, 70.0, 55.0)        # [g]
    meal_t: tuple = (420.0, 720.0, 1140.0)   # meal start times [min]
    inj_t: tuple = (410.0, 710.0, 1130.0, 1380.0)
    w: dict = field(default_factory=lambda: dict(WEIGHTS))
    period: float = 1440.0                    # length of one "day" [min]
    ka: float = None                          # depot absorption rate [1/min]; None = instantaneous jump
    delta: float = 0.0                        # basal-insulin mismatch [mU/L]

    @property
    def amp(self):                            # A_q = kG * carbs  [mg/dL]
        return tuple(self.phys["kG"] * c for c in self.carbs)

    def with_phys(self, **kw):
        return replace(self, phys=dict(self.phys, **kw))

    def with_w(self, **kw):
        return replace(self, w=dict(self.w, **kw))

    def initial_state(self):
        """Fasting steady state (G, X, I, m). With delta = 0 this is the basal state (Gb, 0, Ib, 0)."""
        P = self.phys
        X0 = P["p3"] * self.delta / P["p2"]
        G0 = P["p1"] * P["Gb"] / (P["p1"] + X0)
        return np.array([G0, X0, P["Ib"] + self.delta, 0.0])


NOMINAL = Scenario()


def basal_state(sc=NOMINAL):
    P = sc.phys
    return np.array([P["Gb"], 0.0, P["Ib"], 0.0])


# ----------------------------------------------------------------------------------------
# 2. Piecewise integration (meal onsets/offsets and injections are cut points)
# ----------------------------------------------------------------------------------------
def _breakpoints(sc, days):
    Tm = sc.phys["Tm"]
    pts = {0.0, days * sc.period}
    for d in range(days):
        for t in sc.inj_t:
            pts.add(t + d * sc.period)
        for t in sc.meal_t:
            pts.add(t + d * sc.period); pts.add(min(t + d * sc.period + Tm, days * sc.period))
    return sorted(p for p in pts if 0.0 <= p <= days * sc.period)


def _active_meals(sc, a, b, days):
    """Meals active on the segment [a, b] (tested at the midpoint: no edge problem)."""
    mid, Tm = 0.5 * (a + b), sc.phys["Tm"]
    out = []
    for d in range(days):
        for A, t0 in zip(sc.amp, sc.meal_t):
            if A > 0 and t0 + d * sc.period <= mid < t0 + d * sc.period + Tm:
                out.append((A, t0 + d * sc.period))
    return out


def _smooth_pos(x, eps):
    """(x)_+ and its derivative; smoothed by (x + sqrt(x^2 + eps^2)) / 2 when eps > 0."""
    if eps > 0:
        s = np.sqrt(x * x + eps * eps)
        return 0.5 * (x + s), 0.5 * (1.0 + x / s)
    return (x if x > 0 else 0.0), (1.0 if x > 0 else 0.0)


def _rhs_factory(sc, meals):
    """Right-hand side of (G, X, I, m, running cost[, S]) on one segment."""
    P, W = sc.phys, sc.w
    p1, p2, p3, n, Gb, Ib, tau = (P[k] for k in ("p1", "p2", "p3", "n", "Gb", "Ib", "tau"))
    wh, wl, wI, Gu, Gl, eps = (W[k] for k in ("wh", "wl", "wI", "Gu", "Gl", "eps"))
    Iact = Ib + sc.delta
    ka = sc.ka

    def f(t, y):
        G, X, I, m = y[0], y[1], y[2], y[3]
        h = 0.0
        for A, t0 in meals:
            h += A / tau ** 2 * np.exp(-(t - t0) / tau)
        up, _ = _smooth_pos(G - Gu, eps)
        lo, _ = _smooth_pos(Gl - G, eps)
        l = wh * up * up + wl * lo * lo + wI * I * I
        dI = -n * (I - Iact)
        out = [-p1 * (G - Gb) - X * G + m, -p2 * X + p3 * (I - Ib), dI, -m / tau + h, l]
        if ka is not None:
            S = y[5]
            out[2] += ka * S
            out.append(-ka * S)
        return out
    return f


def integrate(kap, sc=NOMINAL, days=1, y0=None, dt=None, rtol=1e-10, atol=1e-11, keep=False):
    """Integrate the impulsive system.
    Returns the final augmented state (G, X, I, m, cost[, S]); if dt is given, also the trajectory
    on a grid; if keep=True, the list of segments with dense output (used by the adjoint)."""
    y = list(sc.initial_state() if y0 is None else y0)[:4] + [0.0]
    if sc.ka is not None:
        y.append(0.0)
    y = np.array(y, float)
    kd = {}
    for d in range(days):
        for t, k in zip(sc.inj_t, kap):
            kd[t + d * sc.period] = k
    bps = _breakpoints(sc, days)
    ts, Ys, segs = [], [], []
    for a, b in zip(bps[:-1], bps[1:]):
        if a in kd:
            y = y.copy()
            y[2 if sc.ka is None else 5] += kd[a]
        f = _rhs_factory(sc, _active_meals(sc, a, b, days))
        if dt is not None:
            grid = np.arange(np.ceil(a / dt - 1e-9) * dt, b + 1e-9, dt)
            grid = np.clip(grid[(grid >= a - 1e-9) & (grid <= b + 1e-9)], a, b)
            sol = solve_ivp(f, (a, b), y, method="DOP853", rtol=rtol, atol=atol, t_eval=grid)
            ts.append(sol.t); Ys.append(sol.y.T)
        else:
            sol = solve_ivp(f, (a, b), y, method="DOP853", rtol=rtol, atol=atol, dense_output=keep)
        if keep:
            segs.append((a, b, sol))
        y = sol.y[:, -1]
    if dt is not None:
        t_all = np.concatenate(ts); Y_all = np.vstack(Ys)
        _, idx = np.unique(np.round(t_all, 9), return_index=True)   # drop duplicates at junctions
        return y, t_all[idx], Y_all[idx]
    return (y, segs) if keep else y


def trajectory(kap, sc=NOMINAL, days=1, y0=None, dt=0.1):
    _, ts, Y = integrate(kap, sc, days, y0, dt=dt)
    return ts, Y[:, :4]


# ----------------------------------------------------------------------------------------
# 3. Cost and gradient
# ----------------------------------------------------------------------------------------
def cost(kap, sc=NOMINAL, y0=None):
    y = integrate(kap, sc, y0=y0)
    return y[4] + 0.5 * sc.w["rho"] * float(np.sum(np.square(kap)))


def dl_dG(G, w):
    eps = w.get("eps", 0.0)
    up, dup = _smooth_pos(G - w["Gu"], eps)
    lo, dlo = _smooth_pos(w["Gl"] - G, eps)
    return 2 * w["wh"] * up * dup - 2 * w["wl"] * lo * dlo


def gradient_adjoint(kap, sc=NOMINAL, y0=None, lam_T=None, rtol=1e-10, atol=1e-11):
    """dJ/dkappa_j = rho kappa_j + lambda_3(t_j),  lambda' = -grad_Y H,  lambda(T) = lam_T (0 by default).
    The maximal step of 0.1 min keeps the adjoint from missing the short intervals where G > Gu."""
    P, W = sc.phys, sc.w
    p1, p2, p3, n = P["p1"], P["p2"], P["p3"], P["n"]; tau = P["tau"]
    _, segs = integrate(kap, sc, y0=y0, keep=True, rtol=rtol, atol=atol)
    lam = np.zeros(4) if lam_T is None else np.array(lam_T, float)
    pos = {t: i for i, t in enumerate(sc.inj_t)}
    g = np.zeros(len(kap))
    for a, b, sol in reversed(segs):
        def fa(t, l, sol=sol):
            G, X, I, m = sol.sol(t)[:4]
            return [-dl_dG(G, W) + l[0] * (p1 + X), l[0] * G + l[1] * p2,
                    -2 * W["wI"] * I - l[1] * p3 + l[2] * n, -l[0] + l[3] / tau]
        lam = solve_ivp(fa, (b, a), lam, method="DOP853", rtol=rtol, atol=atol, max_step=0.1).y[:, -1]
        if a in pos:
            g[pos[a]] = W["rho"] * kap[pos[a]] + lam[2]
    return g, lam


def gradient_forward(kap, sc=NOMINAL, y0=None, rtol=1e-10, atol=1e-11):
    """Same gradient by forward sensitivities (one forward pass): faster, used for the optimisation
    with a few doses. Each derivative dY/dkappa_j obeys the variational equation with a jump e_3 at t_j."""
    P, W = sc.phys, sc.w
    p1, p2, p3, n = P["p1"], P["p2"], P["p3"], P["n"]; tau = P["tau"]
    Jn = len(kap)
    y = np.array(list(sc.initial_state() if y0 is None else y0)[:4] + [0], float)
    S = np.zeros((Jn, 4)); gint = np.zeros(Jn)            # sensitivities and integrals of dl/dY . s
    kd = {t: (i, k) for i, (t, k) in enumerate(zip(sc.inj_t, kap))}
    bps = _breakpoints(sc, 1)
    for a, b in zip(bps[:-1], bps[1:]):
        if a in kd:
            i, k = kd[a]; y = y.copy(); y[2] += k; S[i] = [0, 0, 1.0, 0]
        meals = _active_meals(sc, a, b, 1); f0 = _rhs_factory(sc, meals)

        def f(t, z):
            Y = z[:5]; dY = f0(t, Y[:5])
            G, X = Y[0], Y[1]; dG = dl_dG(G, W); dI = 2 * W["wI"] * Y[2]
            out = list(dY)
            for j in range(Jn):
                s = z[5 + 4 * j: 9 + 4 * j]
                ds = [-(p1 + X) * s[0] - G * s[1] + s[3], -p2 * s[1] + p3 * s[2], -n * s[2], -s[3] / tau]
                out += ds
            for j in range(Jn):
                s = z[5 + 4 * j: 9 + 4 * j]
                out.append(dG * s[0] + dI * s[2])
            return out
        z0 = np.concatenate([y, S.ravel(), gint])
        z = solve_ivp(f, (a, b), z0, method="DOP853", rtol=rtol, atol=atol).y[:, -1]
        y = z[:5]; S = z[5:5 + 4 * Jn].reshape(Jn, 4); gint = z[5 + 4 * Jn:]
    return sc.w["rho"] * np.asarray(kap) + gint


def kkt_residual(kap, grad, kmax=KMAX):
    """Residual of the gradient projected on the box [0, kmax] (the sum constraint is inactive)."""
    return np.abs(np.asarray(kap) - np.clip(np.asarray(kap) - grad, 0.0, kmax)).max()


def optimise(x0, sc=NOMINAL, method="L-BFGS-B", maxiter=100, grad=None):
    """Minimise J over the admissible doses. grad: 'forward' (default, few doses) or 'adjoint'."""
    x0 = np.asarray(x0, float)
    fun = lambda k: cost(k, sc)
    if grad is None:
        grad = "forward" if len(x0) <= 8 else "adjoint"
    jac = (lambda k: gradient_forward(k, sc)) if grad == "forward" else (lambda k: gradient_adjoint(k, sc)[0])
    if method == "L-BFGS-B":
        r = minimize(fun, x0, jac=jac, method="L-BFGS-B", bounds=Bounds(0, KMAX),
                     options=dict(ftol=1e-15, gtol=1e-9, maxiter=maxiter))
    elif method == "SLSQP":      # explicit total-dose constraint
        # SLSQP sometimes stops with "positive directional derivative for line search" far from a stationary point
        # (typically from the start 0). It is then restarted from its last iterate, at most three times.
        r = None
        for _ in range(4):
            r = minimize(fun, x0 if r is None else r.x, jac=jac, method="SLSQP", bounds=Bounds(0, KMAX),
                         constraints=[LinearConstraint(np.ones((1, len(x0))), -np.inf, KTOT)],
                         options=dict(ftol=1e-10, maxiter=maxiter))
            if r.success:
                break
    elif method == "trust-constr":
        r = minimize(fun, x0, jac=jac, method="trust-constr", bounds=Bounds(0, KMAX),
                     constraints=[LinearConstraint(np.ones((1, len(x0))), -np.inf, KTOT)],
                     options=dict(maxiter=maxiter, gtol=1e-9, xtol=1e-12))
    elif method == "Nelder-Mead":
        r = minimize(fun, x0, method="Nelder-Mead", bounds=Bounds(0, KMAX),
                     options=dict(xatol=1e-7, fatol=1e-12, maxiter=maxiter, maxfev=maxiter))
    else:
        raise ValueError(method)
    return r


# ----------------------------------------------------------------------------------------
# 4. Periodic regime
# ----------------------------------------------------------------------------------------
def periodic_orbit(kap, sc=NOMINAL, n_iter=4):
    """Fixed point of the Poincare map (iteration: the contraction is of order 1e-13 per day)."""
    y0 = basal_state(sc)
    for _ in range(n_iter):
        y0 = integrate(kap, sc, y0=y0)[:4]
    return y0


def cost_periodic(kap, sc=NOMINAL):
    return cost(kap, sc, y0=periodic_orbit(kap, sc))


def gradient_periodic(kap, sc=NOMINAL, n_sweeps=3):
    """Exact gradient of the periodic cost: periodic adjoint lambda(T) = lambda(0),
    obtained by successive sweeps (Psi^T is numerically zero over one day)."""
    y0 = periodic_orbit(kap, sc); lam_T = np.zeros(4)
    for _ in range(n_sweeps):
        g, lam0 = gradient_adjoint(kap, sc, y0=y0, lam_T=lam_T)
        lam_T = lam0
    return g


def monodromy(kap, sc, Tp, y0, rtol=1e-11, atol=1e-13):
    """Monodromy matrix Psi = Phi(T, 0) by integrating the variational equation along the orbit
    (used for a reduced schedule: one injection and one meal per period)."""
    P = sc.phys
    p1, p2, p3, n, tau = P["p1"], P["p2"], P["p3"], P["n"], P["tau"]
    kd = dict(zip(sc.inj_t, kap))
    bps = sorted({0.0, Tp, *sc.inj_t, *sc.meal_t, *(t + P["Tm"] for t in sc.meal_t if t + P["Tm"] < Tp)})
    y = np.array(list(y0) + [0.0]); Phi = np.eye(4); intX = 0.0
    for a, b in zip(bps[:-1], bps[1:]):
        if a in kd:
            y = y.copy(); y[2] += kd[a]
        meals = _active_meals(sc, a, b, 1); f0 = _rhs_factory(sc, meals)

        def f(t, z):
            Y = z[:5]; dY = f0(t, Y); G, X = Y[0], Y[1]
            B = np.array([[-(p1 + X), -G, 0, 1], [0, -p2, p3, 0], [0, 0, -n, 0], [0, 0, 0, -1 / tau]])
            return np.concatenate([dY, (B @ z[5:21].reshape(4, 4)).ravel(), [X]])
        z = solve_ivp(f, (a, b), np.concatenate([y, Phi.ravel(), [intX]]), method="DOP853", rtol=rtol, atol=atol).y[:, -1]
        y, Phi, intX = z[:5], z[5:21].reshape(4, 4), z[21]
    return Phi, intX


# ----------------------------------------------------------------------------------------
# 5. Clinical indices
# ----------------------------------------------------------------------------------------
def indices(G):
    return dict(TIR=100 * np.mean((G >= 70) & (G <= 180)), TAR=100 * np.mean(G > 180),
                TBR=100 * np.mean(G < 70), peak=G.max(), nadir=G.min())


def day_indices(kap, sc=NOMINAL, dt=0.1):
    ts, Y = trajectory(kap, sc, dt=dt)
    return indices(Y[:, 0])


# ----------------------------------------------------------------------------------------
# 6. Glucose-triggered rescue rule (Section VII-L), one patient
# ----------------------------------------------------------------------------------------
def day_with_rescue(kap, sc=NOMINAL, threshold=80.0, rescue_carb=15.0, lockout=30.0, dt=0.1,
                    rtol=1e-10, atol=1e-11):
    """Nominal day with a rescue rule: whenever G < threshold, rescue_carb grams of fast carbohydrate
    are taken, at most once every `lockout` minutes. In the model this is an extra meal of size
    kG * rescue_carb [mg/dL] starting at that time, with the same absorption kinetics as a meal.
    Returns (t, Y, rescue_times)."""
    P = sc.phys; Tm = P["Tm"]; T = sc.period
    A_resc = P["kG"] * rescue_carb
    kd = dict(zip(sc.inj_t, kap))
    fixed = set(_breakpoints(sc, 1))
    meals = [(A, t0) for A, t0 in zip(sc.amp, sc.meal_t) if A > 0]
    resc = []
    y = np.array(list(sc.initial_state()) + [0.0], float)
    t = 0.0
    next_allowed = 0.0
    ts_all, Y_all = [], []
    guard = 0
    while t < T - 1e-9:
        guard += 1
        if guard > 5000:
            raise RuntimeError("too many segments")
        # next cut point: next fixed breakpoint, end of an active rescue/meal pulse, or end of the lockout
        cands = [b for b in fixed if b > t + 1e-9]
        cands += [ts + Tm for _, ts in meals if ts + Tm > t + 1e-9]
        if next_allowed > t + 1e-9:
            cands.append(next_allowed)
        b = min(min(cands), T)
        act = [(A, t0) for A, t0 in meals if t0 - 1e-9 <= 0.5 * (t + b) < t0 + Tm]
        f = _rhs_factory(sc, act)
        ev = lambda tt, yy: yy[0] - threshold
        ev.terminal = True; ev.direction = -1
        locked = t < next_allowed - 1e-9           # no rescue can fire during the lockout
        grid = np.arange(np.ceil(t / dt - 1e-9) * dt, b + 1e-9, dt)
        grid = np.clip(grid[(grid >= t - 1e-9) & (grid <= b + 1e-9)], t, b)
        sol = solve_ivp(f, (t, b), y, method="DOP853", rtol=rtol, atol=atol, t_eval=grid,
                        events=None if locked else ev)
        ts_all.append(sol.t); Y_all.append(sol.y.T)
        if sol.status == 1:                        # glucose crossed the threshold downwards
            te = sol.t_events[0][0]
            y = sol.y_events[0][0].copy()
            t = te
            resc.append(te); meals.append((A_resc, te)); next_allowed = te + lockout
            continue
        y = sol.y[:, -1]
        t = b
        # injection at the new start point
        if t in kd and t < T - 1e-9:
            y = y.copy(); y[2] += kd[t]
        # at a lockout end (or any cut point) glucose may already be below the threshold
        if y[0] < threshold and t >= next_allowed - 1e-9 and t < T - 1e-9:
            resc.append(t); meals.append((A_resc, t)); next_allowed = t + lockout
    t_all = np.concatenate(ts_all); Y = np.vstack(Y_all)
    _, idx = np.unique(np.round(t_all, 9), return_index=True)
    return t_all[idx], Y[idx, :4], resc


# ----------------------------------------------------------------------------------------
# 7. Virtual population (vectorised Runge-Kutta 4, fixed step 0.25 min)
# ----------------------------------------------------------------------------------------
def population(kap, N=300, seed=0, sig=0.08, a_unc=0.25, jit=20.0, days=3, dt=0.25, sc=NOMINAL,
               follow_meals=False, lead=10.0, rescue=False, rescue_thr=80.0, rescue_carb=15.0,
               lockout=30.0, max_rescues=12):
    """Apply the fixed doses kap to N virtual patients without re-optimisation.
    Parameters p1, p2, p3, n: independent log-normal factors of standard deviation `sig`;
    meal loads: uniform +-a_unc; meal times: uniform +-jit minutes. Indices are computed on the last day.
    follow_meals: the three pre-meal injections are taken `lead` minutes before each patient's meal
    (instead of at the clock times of sc.inj_t). rescue: glucose-triggered rescue rule of Section VII-L."""
    rng = np.random.default_rng(seed); P = sc.phys
    lognorm = lambda: np.exp(rng.normal(0.0, sig, N))
    p1, p2, p3, n = P["p1"] * lognorm(), P["p2"] * lognorm(), P["p3"] * lognorm(), P["n"] * lognorm()
    A = np.array(sc.amp)[None, :] * (1 + rng.uniform(-a_unc, a_unc, (N, 3)))
    th = np.array(sc.meal_t)[None, :] + rng.uniform(-jit, jit, (N, 3))
    Gb, Ib, tau, Tm = P["Gb"], P["Ib"], P["tau"], P["Tm"]
    y = np.tile([Gb, 0.0, Ib, 0.0], (N, 1))
    # injection schedule: step index -> list of (patient index array, dose)
    sched = {}
    for d in range(days):
        for j, k in enumerate(kap):
            if follow_meals and j < 3:
                idx = np.round((th[:, j] - lead + d * T_DAY) / dt).astype(int)
            else:
                idx = np.full(N, int(round((sc.inj_t[j] + d * T_DAY) / dt)))
            for i in np.unique(idx):
                sched.setdefault(int(i), []).append((np.where(idx == i)[0], k))
    resc_t = np.full((N, max_rescues), np.nan); resc_n = np.zeros(N, int)
    next_ok = np.zeros(N); A_resc = P["kG"] * rescue_carb

    def h(t):
        s = np.zeros(N)
        for d in range(days):
            for q in range(3):
                t0 = th[:, q] + d * T_DAY
                s += np.where((t >= t0) & (t < t0 + Tm), A[:, q] / tau ** 2 * np.exp(-(t - t0) / tau), 0.0)
        if rescue:
            for r in range(max_rescues):
                t0 = resc_t[:, r]
                on = np.nan_to_num(t0, nan=1e18)
                s += np.where((t >= on) & (t < on + Tm), A_resc / tau ** 2 * np.exp(-(t - on) / tau), 0.0)
        return s

    def F(t, y):
        G, X, I, m = y.T
        return np.stack([-p1 * (G - Gb) - X * G + m, -p2 * X + p3 * (I - Ib), -n * (I - Ib), -m / tau + h(t)], 1)
    G_last, t_last = [], []
    for i in range(int(days * T_DAY / dt)):
        t = i * dt
        if i in sched:
            for who, k in sched[i]:
                y[who, 2] += k
        if rescue:
            fire = (y[:, 0] < rescue_thr) & (t >= next_ok) & (resc_n < max_rescues)
            if fire.any():
                ip = np.where(fire)[0]
                resc_t[ip, resc_n[ip]] = t; resc_n[ip] += 1; next_ok[ip] = t + lockout
        k1 = F(t, y); k2 = F(t + dt / 2, y + dt / 2 * k1); k3 = F(t + dt / 2, y + dt / 2 * k2); k4 = F(t + dt, y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if t >= (days - 1) * T_DAY:
            G_last.append(y[:, 0].copy()); t_last.append(t + dt - (days - 1) * T_DAY)
    G = np.array(G_last)                              # (time, patients)
    return dict(t=np.array(t_last), G=G,
                TIR=100 * np.mean((G >= 70) & (G <= 180), 0),
                TAR=100 * np.mean(G > 180, 0), TBR=100 * np.mean(G < 70, 0), minG=G.min(0))


# ----------------------------------------------------------------------------------------
# 8. Conversion of plasma-equivalent doses to units (Remark VII.2, Section VII-O)
# ----------------------------------------------------------------------------------------
def doses_in_units(kap, VI=8.4, ke=0.138, n=0.05, factor=15.0):
    """Insulin units giving the same area under the plasma-insulin curve as a plasma jump:
    D = factor * kappa * VI * ke / (1000 n)."""
    return factor * np.asarray(kap) * VI * ke / (1000.0 * n)
