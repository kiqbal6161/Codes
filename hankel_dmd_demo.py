# Assignment 5: small demo of Hankel DMD on the lecture's "Case 1" system
#   x1+ = mu x1,  x2+ = lam (x2 - x1^2)
# Koopman eigenvalues for the invariant subspace span{x1, x2, x1^2}: mu, lam, mu^2.
# We measure ONLY ONE scalar signal y = x1 + x2 and use time delays.
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
np.set_printoptions(precision=5, suppress=True)

mu, lam = 0.9, 0.5
def step(x): return np.array([mu * x[0], lam * (x[1] - x[0] ** 2)])

# data: one trajectory, scalar measurement
m = 40
x = np.array([1.0, 0.5]); Ys = []
for k in range(m + 20):
    Ys.append(x[0] + x[1]); x = step(x)
Ys = np.array(Ys)

def hankel_dmd(y, d, r=None):
    """y: scalar time series, d: number of delays (rows of Hankel matrix)."""
    ncol = len(y) - d
    H = np.array([y[k:k + d] for k in range(ncol + 1)]).T   # d x (ncol+1)
    X, Yp = H[:, :-1], H[:, 1:]
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    if r is None: r = int(np.sum(s > 1e-10 * s[0]))
    U, s, V = U[:, :r], s[:r], Vh[:r].conj().T
    Atil = U.conj().T @ Yp @ V / s
    evals, W = np.linalg.eig(Atil)
    Phi = Yp @ V / s @ W                       # DMD modes
    return evals, Phi, s, H

print("true Koopman eigenvalues seen by y = x1 + x2:", sorted([mu, lam, mu**2]))
for d in (1, 2, 3, 5, 8):
    ev, _, s, _ = hankel_dmd(Ys[:m], d)
    print(f"delays d={d}: singular values {s[:5]} -> eigenvalues {np.sort(ev.real)}")

# prediction using d=5 (rank picked automatically = 3)
ev, Phi, s, H = hankel_dmd(Ys[:m], 5)
b = np.linalg.lstsq(Phi, H[:, 0], rcond=None)[0]           # mode amplitudes
pred = np.array([(Phi[0] * b * ev ** k).real.sum() for k in range(m + 20)])
print("max prediction error over 60 steps (trained on 40):", np.abs(pred - Ys).max())

# compare: plain DMD on the scalar (d=1) can only fit one exponential
ev1, Phi1, _, H1 = hankel_dmd(Ys[:m], 1)
b1 = np.linalg.lstsq(Phi1, H1[:, 0], rcond=None)[0]
pred1 = np.array([(Phi1[0] * b1 * ev1 ** k).real.sum() for k in range(m + 20)])

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
k = np.arange(m + 20)
ax[0].plot(k, Ys, "ko", ms=3, label="measured $y_k=x_1+x_2$")
ax[0].plot(k, pred, "b-", label="Hankel DMD, 5 delays")
ax[0].plot(k, pred1, "r--", label="no delays (1 mode)")
ax[0].axvline(m - 1, color="gray", ls=":"); ax[0].text(m, 0.8, "prediction →", color="gray")
ax[0].set_xlabel("k"); ax[0].legend(); ax[0].set_title("Reconstruction and prediction")
th = np.linspace(0, 2 * np.pi, 200)
ax[1].plot(np.cos(th), np.sin(th), "k:", lw=0.8)
ax[1].plot([mu, lam, mu**2], [0, 0, 0], "ko", mfc="none", ms=12, label="true $\\mu,\\lambda,\\mu^2$")
ax[1].plot(ev.real, ev.imag, "bx", ms=9, label="Hankel DMD")
ax[1].set_aspect("equal"); ax[1].set_xlim(-0.2, 1.1); ax[1].set_ylim(-0.5, 0.5)
ax[1].legend(loc="lower left"); ax[1].set_title("Eigenvalues")
fig.tight_layout(); fig.savefig("../figures/hankel_dmd_demo.png", dpi=150)
