# Assignment 2: checking the least-squares gradient on a small example
# Example from Strang, Introduction to Linear Algebra, Sec 4.3:
# fit a line y = C + D t through (0,6), (1,0), (2,0)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

t = np.array([0.0, 1.0, 2.0])
y = np.array([6.0, 0.0, 0.0])
Phi = np.column_stack([np.ones_like(t), t])   # rows are [1, t_n]

def loss(th):
    e = y - Phi @ th
    return e @ e

def grad(th):
    # dL/dtheta = -2 y^T Phi + 2 theta^T Phi^T Phi   (slide 24, eq. 73)
    return -2 * y @ Phi + 2 * th @ Phi.T @ Phi

print("Phi^T Phi =\n", Phi.T @ Phi)
print("Phi^T y   =", Phi.T @ y)

theta = np.linalg.solve(Phi.T @ Phi, Phi.T @ y)
print("theta*    =", theta)
print("residual  =", y - Phi @ theta, " loss =", loss(theta))
print("grad at theta* =", grad(theta))

# check the formula against finite differences at another point
th = np.array([1.0, 1.0])
h = 1e-6
fd = np.array([(loss(th + h*np.eye(2)[i]) - loss(th - h*np.eye(2)[i])) / (2*h) for i in range(2)])
print("at theta=(1,1): loss =", loss(th), " formula grad =", grad(th), " finite diff =", fd)

# gradient descent from (0,0)
print("eig of Hessian 2 Phi^T Phi:", np.linalg.eigvalsh(2 * Phi.T @ Phi))
th = np.zeros(2); lr = 0.05; path = [th.copy()]; L = [loss(th)]
for k in range(200):
    th = th - lr * grad(th)
    path.append(th.copy()); L.append(loss(th))
print("GD after 200 steps:", th, " loss", L[-1])
for k in (1, 10, 50, 100, 200):
    print(f"  step {k}: theta = {path[k]}, loss = {L[k]:.4f}")

path = np.array(path)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
tt = np.linspace(-0.3, 2.3, 50)
ax[0].plot(t, y, "ko", ms=7, label="data")
ax[0].plot(tt, theta[0] + theta[1]*tt, "b", label="best line y = 5 - 3t")
for n in range(3):
    ax[0].plot([t[n], t[n]], [y[n], (Phi @ theta)[n]], "r--")
ax[0].set_title("Least-squares fit (red = residuals 1, -2, 1)"); ax[0].legend()
C, D = np.meshgrid(np.linspace(-1, 8, 200), np.linspace(-6, 2, 200))
Z = sum((y[n] - C - D*t[n])**2 for n in range(3))
ax[1].contour(C, D, Z, levels=np.geomspace(6.5, 120, 15), cmap="viridis")
ax[1].plot(path[:, 0], path[:, 1], "r.-", ms=3, lw=1, label="gradient descent")
ax[1].plot(*theta, "k*", ms=12, label="(5, -3)")
ax[1].set_xlabel("C (intercept)"); ax[1].set_ylabel("D (slope)")
ax[1].set_title("Loss contours"); ax[1].legend()
ax[2].semilogy(np.array(L) - loss(theta) + 1e-16)
ax[2].set_xlabel("step"); ax[2].set_title("L(theta_k) - L(theta*)")
fig.tight_layout()
fig.savefig("../figures/least_squares_example.png", dpi=150)
