# Assignment 3: supply-chain MPC case study (lecture slides p19-23)
# Python version (cvxpy). A MATLAB version is in supply_chain_mpc.m.
import numpy as np, cvxpy as cp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

n, m = 5, 9
xmax, umax = 1.0, 0.05
x0 = np.array([1, 0, 0, 1, 1.0])
# links:   1    2    3    4    5    6    7    8      9
tail = [1, 1, 1, 3, 3, 4, 2, 5, 4]
head = [5, 3, 2, 5, 2, 3, 4, None, None]   # None = leaves the network (sale)
Ain = np.zeros((n, m)); Aout = np.zeros((n, m))
for j in range(m):
    Aout[tail[j]-1, j] = 1
    if head[j] is not None:
        Ain[head[j]-1, j] = 1
B = Ain - Aout
s = np.array([1]*7 + [-1]*2, dtype=float)          # shipping cost / sales revenue

W = lambda x: np.sum(x + x**2)
S = lambda u: s @ u

def plan(xinit, T, terminal=True):
    """Solve the T-step problem from xinit. Returns (u plan, x plan, optimal value)."""
    x = cp.Variable((n, T+1)); u = cp.Variable((m, T))
    cost = 0; cons = [x[:, 0] == xinit]
    for k in range(T):
        cost += cp.sum(x[:, k]) + cp.sum_squares(x[:, k]) + s @ u[:, k]
        cons += [x[:, k+1] == x[:, k] + B @ u[:, k],
                 Aout @ u[:, k] <= x[:, k],
                 u[:, k] >= 0, u[:, k] <= umax,
                 x[:, k+1] >= 0, x[:, k+1] <= xmax]
    if terminal:
        cost += 10 * cp.sum(x[:, T])
    prob = cp.Problem(cp.Minimize(cost), cons)
    prob.solve(solver=cp.CLARABEL)
    return u.value, x.value, prob.value

def run_mpc(T, steps=50):
    x = np.zeros((n, steps+1)); u = np.zeros((m, steps)); x[:, 0] = x0
    for t in range(steps):
        up, _, _ = plan(x[:, t], T)
        u[:, t] = np.clip(up[:, 0], 0, None)
        x[:, t+1] = x[:, t] + B @ u[:, t]
    cost = sum(W(x[:, t]) + S(u[:, t]) for t in range(steps))
    return x, u, cost

if __name__ == "__main__":
    print("B = Ain - Aout =\n", B.astype(int))
    # "optimal" cost: one long-horizon problem (50 steps is enough, stock is gone by t~30)
    uo, xo, Vopt = plan(x0, 50, terminal=False)
    print(f"Optimal (50-step open-loop) cost: {Vopt:.2f}   [slide: 68.2]")
    xm, um, Jm = run_mpc(5)
    print(f"MPC cost with T=5: {Jm:.2f}   [slide: 69.5]")
    print("time when all stock is gone (MPC):", np.argmax(xm.sum(0) < 1e-4))
    print("total sold by MPC:", um[7:].sum().round(4), " total shipping:", um[:7].sum().round(4))
    # sensitivity to horizon
    print("Horizon study:")
    hor = [1, 2, 3, 5, 8, 10, 15]
    costs = []
    for T in hor:
        _, _, J = run_mpc(T); costs.append(J)
        print(f"  T={T:2d}: closed-loop cost {J:.2f}")
    # constraint check
    print("max x:", xm.max().round(4), " min x:", xm.min().round(6), " max u:", um.max().round(4))
    print("max (Aout u - x):", max((Aout @ um[:, t] - xm[:, t]).max() for t in range(50)).round(8))

    # Figure 1: same plots as slide p22
    t = np.arange(51)
    fig, ax = plt.subplots(2, 2, figsize=(11, 5.5), sharex=True)
    for col, (x, u, name) in enumerate([(xm, um, "MPC (T = 5)"), (xo, uo, "Optimal")]):
        ax[0, col].step(t, x[2], "k-", where="post", label="$x_3$")
        ax[0, col].step(t, x[0], "k--", where="post", label="$x_1$")
        ax[1, col].step(t[:-1], u[3], "k-", where="post", label="$u_4$")
        ax[1, col].step(t[:-1], u[2], "k--", where="post", label="$u_3$")
        ax[0, col].set_title(name); ax[0, col].legend(); ax[1, col].legend()
        ax[1, col].set_xlabel("t"); ax[1, col].set_ylim(0, 0.06)
    ax[0, 0].set_ylabel("$x_1(t)$, $x_3(t)$"); ax[1, 0].set_ylabel("$u_3(t)$, $u_4(t)$")
    fig.tight_layout(); fig.savefig("../figures/fig1_mpc_vs_optimal.png", dpi=150); plt.close(fig)

    # Figure 2: all inventories and the sales under MPC
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for i in range(n):
        ax[0].step(t, xm[i], where="post", label=f"node {i+1}")
    ax[0].set_title("Inventory at each node (MPC)"); ax[0].set_xlabel("t"); ax[0].legend()
    ax[1].step(t[:-1], um[7], where="post", label="$u_8$ (sales from node 5)")
    ax[1].step(t[:-1], um[8], where="post", label="$u_9$ (sales from node 4)")
    ax[1].axhline(umax, color="k", ls=":", lw=1)
    ax[1].set_title("Sales flows (MPC)"); ax[1].set_xlabel("t"); ax[1].legend()
    fig.tight_layout(); fig.savefig("../figures/fig2_inventory_and_sales.png", dpi=150); plt.close(fig)

    # Figure 3: horizon study
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot(hor, costs, "o-", label="MPC closed-loop cost")
    ax.axhline(Vopt, color="r", ls="--", label=f"optimal {Vopt:.1f}")
    ax.set_xlabel("horizon T"); ax.set_ylabel("total cost"); ax.legend()
    ax.set_title("Effect of the horizon")
    fig.tight_layout(); fig.savefig("../figures/fig3_horizon_study.png", dpi=150); plt.close(fig)
