"""
Numerical experiments for the Girsanov theorem report (Assignment 1).

Experiment 1: constant drift removal. Check E[Z_T] = 1 and that the
              drift-adjusted process is a standard Brownian motion under Q.
Experiment 2: Girsanov as importance sampling for a rare event P(W_T > a).
Experiment 3: the reference-probability (Kallianpur-Striebel) filter from the
              lecture, built from the Girsanov density, compared with the
              Kalman-Bucy filter on a scalar linear system.

Run:  python girsanov_experiments.py   (writes PNGs to ../figures and
      prints the numbers quoted in the report)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
rng = np.random.default_rng(2026)


# ---------------------------------------------------------------------------
# Experiment 1: removing a constant drift
# X_t = mu t + W_t under P.  Take theta = mu, Z_T = exp(-mu W_T - mu^2 T / 2).
# Under Q (dQ = Z_T dP) the process X_t = W_t + mu t should be a Q-Brownian motion.
# ---------------------------------------------------------------------------
def experiment1(mu=0.8, T=1.0, n_paths=200_000, n_steps=200):
    dt = T / n_steps
    dW = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))
    W = np.cumsum(dW, axis=1)
    WT = W[:, -1]
    X = W + mu * dt * np.arange(1, n_steps + 1)   # X_t = W_t + mu t
    XT = X[:, -1]
    Z = np.exp(-mu * WT - 0.5 * mu**2 * T)

    w = Z / Z.mean()  # self-normalised (Z.mean() should already be ~1)
    out = {
        "E_P[Z_T]": Z.mean(),
        "E_P[X_T]": XT.mean(),
        "E_Q[X_T]": np.mean(Z * XT),
        "Var_Q[X_T]": np.mean(Z * XT**2) - np.mean(Z * XT) ** 2,
        "E_Q[X_T^4]/3": np.mean(Z * XT**4) / 3.0,  # should be T^2 = 1
    }
    # quadratic variation of X along one path (identical under P and Q)
    qv = np.sum(np.diff(np.concatenate([np.zeros((5, 1)), X[:5]], axis=1), axis=1) ** 2, axis=1)
    out["quadratic variation (5 paths)"] = qv

    # check the increment over [0.5, 1] is independent-looking N(0, 0.5) under Q
    half = n_steps // 2
    inc = XT - X[:, half - 1]
    out["E_Q[X_T - X_0.5]"] = np.mean(Z * inc)
    out["Var_Q[X_T - X_0.5]"] = np.mean(Z * inc**2) - np.mean(Z * inc) ** 2
    out["Cov_Q(X_0.5, X_T - X_0.5)"] = np.mean(Z * inc * X[:, half - 1]) - np.mean(Z * inc) * np.mean(Z * X[:, half - 1])

    # Figure 1: histogram of X_T under P vs reweighted under Q
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.linspace(-4, 5, 90)
    grid = np.linspace(-4, 5, 400)
    ax[0].hist(XT, bins=bins, density=True, alpha=0.55, label="samples of $X_T$ under P")
    ax[0].hist(XT, bins=bins, weights=w, density=True, alpha=0.55, label="same samples, weighted by $Z_T$")
    ax[0].plot(grid, norm.pdf(grid, mu * T, np.sqrt(T)), "k--", lw=1, label=r"$N(\mu T, T)$")
    ax[0].plot(grid, norm.pdf(grid, 0, np.sqrt(T)), "k-", lw=1, label=r"$N(0, T)$")
    ax[0].set_title(r"Terminal value $X_T$ ($\mu=0.8$, $T=1$)")
    ax[0].legend(fontsize=7, loc="upper left")
    # a few paths, coloured by their weight
    idx = rng.choice(n_paths, 40, replace=False)
    t = dt * np.arange(1, n_steps + 1)
    zmax = np.quantile(Z[idx], 0.95)
    for i in idx:
        ax[1].plot(t, X[i], color=plt.cm.viridis(min(Z[i] / zmax, 1.0)), lw=0.8)
    ax[1].plot(t, mu * t, "r--", lw=1.5, label=r"P-mean $\mu t$")
    ax[1].axhline(0, color="k", lw=1, label="Q-mean 0")
    ax[1].set_title("Paths of $X_t$ coloured by weight $Z_T$ (yellow = heavy)")
    ax[1].set_xlabel("t")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_drift_removal.png"), dpi=160)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Experiment 2: importance sampling of p = P(W_T > a)
# Sample under Q where W has drift a/T, reweight with dP/dQ.
# ---------------------------------------------------------------------------
def experiment2(a=4.0, T=1.0, sizes=(10**3, 10**4, 10**5, 10**6), reps=50):
    exact = norm.sf(a / np.sqrt(T))
    theta = a / T
    rows = []
    for n in sizes:
        naive, isamp = [], []
        for _ in range(reps):
            W = rng.normal(0, np.sqrt(T), n)
            naive.append(np.mean(W > a))
            # under Q: W_T = theta T + B_T, B ~ Q-BM ; dP/dQ = exp(-theta W_T + theta^2 T / 2)
            Wq = theta * T + rng.normal(0, np.sqrt(T), n)
            lr = np.exp(-theta * Wq + 0.5 * theta**2 * T)
            isamp.append(np.mean((Wq > a) * lr))
        naive, isamp = np.array(naive), np.array(isamp)
        rows.append((n, naive.mean(), np.abs(naive - exact).mean() / exact,
                     isamp.mean(), np.abs(isamp - exact).mean() / exact))

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ns = [r[0] for r in rows]
    ax.loglog(ns, [r[2] for r in rows], "o-", label="plain Monte Carlo")
    ax.loglog(ns, [r[4] for r in rows], "s-", label="Girsanov importance sampling")
    ax.set_xlabel("number of samples")
    ax.set_ylabel("mean relative error")
    ax.set_title(r"Estimating $P(W_1>4)\approx 3.17\times10^{-5}$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_importance_sampling.png"), dpi=160)
    plt.close(fig)
    return exact, rows


# ---------------------------------------------------------------------------
# Experiment 3: reference-probability filter vs Kalman-Bucy
#   dx = -a x dt + b dV,   dy = c x dt + dW,  x0 ~ N(m0, p0)
# Under the reference measure Q, y is a Brownian motion independent of x,
# and dP/dQ = Lambda_t = exp( int c x dy - 1/2 int c^2 x^2 ds ).
# Kallianpur-Striebel:  E[x_t | Y_t] = E_Q[x_t Lambda_t | Y_t] / E_Q[Lambda_t | Y_t].
# We approximate E_Q[ . | Y_t] by averaging over N independent copies of x
# (that is exactly what independence under Q allows).
# ---------------------------------------------------------------------------
def experiment3(a=1.0, b=1.0, c=4.0, m0=1.0, p0=1.0, T=8.0, dt=1e-3, N=5000):
    n = int(T / dt)
    t = dt * np.arange(n + 1)
    # true system and observation
    x = np.empty(n + 1)
    x[0] = m0 + np.sqrt(p0) * rng.normal()
    dy = np.empty(n)
    for k in range(n):
        dy[k] = c * x[k] * dt + np.sqrt(dt) * rng.normal()
        x[k + 1] = x[k] - a * x[k] * dt + b * np.sqrt(dt) * rng.normal()

    # Kalman-Bucy filter (exact optimal filter for this linear-Gaussian case)
    m = np.empty(n + 1); P = np.empty(n + 1)
    m[0], P[0] = m0, p0
    for k in range(n):
        m[k + 1] = m[k] - a * m[k] * dt + P[k] * c * (dy[k] - c * m[k] * dt)
        P[k + 1] = P[k] + (-2 * a * P[k] + b**2 - c**2 * P[k] ** 2) * dt

    # Girsanov / Kallianpur-Striebel filter, no resampling
    xi = m0 + np.sqrt(p0) * rng.normal(size=N)
    logL = np.zeros(N)
    ks_mean = np.empty(n + 1); ks_ess = np.empty(n + 1)
    # same thing with resampling (bootstrap particle filter)
    xr = xi.copy(); logLr = np.zeros(N)
    pf_mean = np.empty(n + 1)

    def summarize(xp, lg):
        w = np.exp(lg - lg.max()); w /= w.sum()
        return np.sum(w * xp), 1.0 / np.sum(w**2), w

    ks_mean[0], ks_ess[0], _ = summarize(xi, logL)
    pf_mean[0] = xr.mean()
    for k in range(n):
        # Girsanov log-weight increment: c x dy - 1/2 c^2 x^2 dt
        logL += c * xi * dy[k] - 0.5 * c**2 * xi**2 * dt
        logLr += c * xr * dy[k] - 0.5 * c**2 * xr**2 * dt
        # signal particles evolve by their own (prior) dynamics
        xi = xi - a * xi * dt + b * np.sqrt(dt) * rng.normal(size=N)
        xr = xr - a * xr * dt + b * np.sqrt(dt) * rng.normal(size=N)
        ks_mean[k + 1], ks_ess[k + 1], _ = summarize(xi, logL)
        pf_mean[k + 1], ess_r, w = summarize(xr, logLr)
        if ess_r < N / 2:  # resample when weights get uneven
            idx = rng.choice(N, N, p=w)
            xr = xr[idx]; logLr = np.zeros(N)

    rmse = lambda e: np.sqrt(np.mean((e - x) ** 2))
    res = {
        "RMSE Kalman-Bucy": rmse(m),
        "RMSE Girsanov weights, no resampling": rmse(ks_mean),
        "RMSE Girsanov weights + resampling": rmse(pf_mean),
        "RMSE prior mean only (no data)": rmse(m0 * np.exp(-a * t)),
        "max |PF - KB|": np.max(np.abs(pf_mean - m)),
        "ESS at t=0.5,1,2,4,8 (no resampling)": [ks_ess[int(s / dt)] for s in (0.5, 1, 2, 4, 8)],
        "steady-state Riccati P_inf": P[-1],
    }

    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                           gridspec_kw={"height_ratios": [2.2, 1]})
    ax[0].plot(t, x, color="0.6", lw=1, label="true state $x_t$")
    ax[0].plot(t, m, "k", lw=1.6, label="Kalman-Bucy")
    ax[0].plot(t, pf_mean, "C0--", lw=1.3, label="Girsanov weights + resampling")
    ax[0].plot(t, ks_mean, "C3", lw=1.0, alpha=0.8, label="Girsanov weights, no resampling")
    ax[0].legend(fontsize=8, ncol=2)
    ax[0].set_title("Reference-probability filter built from the Girsanov density")
    ax[1].semilogy(t, ks_ess, "C3")
    ax[1].set_ylabel("effective sample size")
    ax[1].set_xlabel("t")
    ax[1].set_title(f"Weight degeneracy without resampling (N = {N})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_reference_filter.png"), dpi=160)
    plt.close(fig)
    return res


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    print("=== Experiment 1 ===")
    for k, v in experiment1().items():
        print(f"{k:35s} {v}")
    print("\n=== Experiment 2 ===")
    exact, rows = experiment2()
    print(f"exact P(W_1 > 4) = {exact:.4e}")
    print(f"{'n':>8} {'naive mean':>12} {'naive relerr':>13} {'IS mean':>12} {'IS relerr':>10}")
    for r in rows:
        print(f"{r[0]:8d} {r[1]:12.3e} {r[2]:13.3f} {r[3]:12.4e} {r[4]:10.4f}")
    print("\n=== Experiment 3 ===")
    for k, v in experiment3().items():
        print(f"{k:40s} {v}")
