"""Numerical audit of Proposition 1 (quadratic forgetting model) and Corollary 1 (convexity)."""
import numpy as np
rng = np.random.default_rng(0)
# 1) scalar recursion versus closed form
for (hR, ht, w, eta) in [(1.0, 2.0, 0.0, 0.05), (1.0, 2.0, 0.1, 0.05), (0.5, 3.0, 0.3, 0.1)]:
    thR, tht = 1.0, 0.0                         # optima of the remaining tasks and of task t
    kap = (1 - w) * hR + w * ht; thF = ((1 - w) * hR * thR + w * ht * tht) / kap
    th = tht; err = 0
    for s in range(1, 200):
        th = th - eta * ((1 - w) * hR * (th - thR) + w * ht * (th - tht))
        eps_sim = 0.5 * ht * (th - tht) ** 2
        u = (1 - w) * hR / kap
        eps_cf = 0.5 * ht * (u * (thR - tht)) ** 2 * (1 - (1 - eta * kap) ** s) ** 2
        err = max(err, abs(eps_sim - eps_cf))
    print(f'hR={hR} ht={ht} w={w}: max |sim - closed form| = {err:.2e}')
# 2) matrix case: closed form with H_F
d = 6
A = rng.normal(size=(d, d)); HR = A @ A.T / d + 0.1 * np.eye(d)
B = rng.normal(size=(d, d)); Ht = B @ B.T / d + 0.1 * np.eye(d)
thR = rng.normal(size=d); tht = np.zeros(d); w = 0.2; eta = 0.05
HF = (1 - w) * HR + w * Ht; thF = np.linalg.solve(HF, (1 - w) * HR @ thR + w * Ht @ tht)
th = tht.copy(); M = np.eye(d) - eta * HF; err = 0
for s in range(1, 150):
    th = th - eta * (HF @ th - ((1 - w) * HR @ thR + w * Ht @ tht))
    cf = thF + np.linalg.matrix_power(M, s) @ (tht - thF)
    err = max(err, np.abs(th - cf).max())
print('matrix case max error', err)
# 3) convexity of u(w)^2 for beta >= 2/3 and of g(rho) = u(w(rho))^2
for beta in [2/3, 1.0, 3.0, 0.5]:
    w = np.linspace(0, 1, 2001); u = (1 - w) / (1 + (beta - 1) * w)
    d2 = np.diff(u ** 2, 2)
    nt, nR = 1.0, 9.0; rho = np.linspace(0, 1, 2001); ww = rho * nt / (rho * nt + nR)
    g = ((1 - ww) / (1 + (beta - 1) * ww)) ** 2
    print(f'beta={beta:.3f}: min second difference u^2 = {d2.min():.2e}, g(rho) = {np.diff(g, 2).min():.2e}')
# 4) concentration: E[g(rho)] grows with HHI at fixed E[rho] (Monte Carlo, p = 0.5)
beta = 2.0; p = 0.5
for m in [1, 2, 4, 8, 16]:
    s = rng.binomial(1, 1 - p, size=(200000, m)).mean(1)       # equal shares, HHI = 1/m
    ww = s * 1.0 / (s * 1.0 + 9.0); g = ((1 - ww) / (1 + (beta - 1) * ww)) ** 2
    print(f'm={m:2d} HHI={1/m:.3f}: P(orphan)={np.mean(s == 0):.4f} (p^m={p**m:.4f}), E[g]={g.mean():.4f}')
