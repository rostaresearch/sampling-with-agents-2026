"""RKHS-DHAM on a 1D double well: soft kernel-anchor states, DHAM combination
of biased windows, absorbing MFPT, and MFPT-directed bias optimisation.

Self-contained: numpy + scipy + matplotlib. Run with

    python rkhs_dham_1d.py
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

# np.trapezoid on NumPy >= 2, np.trapz on NumPy 1.x
_trapz = getattr(np, "trapezoid", None) or np.trapz

# --------------------------------------------------------------------------
# System: tilted double well, barrier ~8 kcal/mol (~14 kT), overdamped Langevin
# --------------------------------------------------------------------------
KBT = 0.5961        # kcal/mol at 300 K
BETA = 1.0 / KBT
BARRIER = 8.0       # kcal/mol
TILT = 0.5
XMIN, XMAX = -1.7, 1.7
X_START, X_TARGET = -1.0, 1.0
D = 1.0             # diffusion constant
DT = 2.0e-4
LAG = 25            # frames between lagged pairs


def V(x):
    return BARRIER * (x ** 2 - 1.0) ** 2 + TILT * x


def dV(x):
    return 4.0 * BARRIER * x * (x ** 2 - 1.0) + TILT


def analytic_mfpt(bias_fn=None, n=20001):
    """Exact MFPT X_START -> X_TARGET for overdamped 1D Langevin.

        tau = (1/D) INT_a^b dy e^{+beta U(y)} INT_xmin^y dz e^{-beta U(z)}

    with a reflecting boundary at XMIN.  U = V + bias.
    """
    x = np.linspace(XMIN, XMAX, n)
    U = V(x) + (bias_fn(x) if bias_fn is not None else 0.0)
    U = U - U.min()
    inner = np.concatenate([[0.0], np.cumsum(np.diff(x) * 0.5 * (np.exp(-BETA * U[1:]) + np.exp(-BETA * U[:-1])))])
    ia, ib = np.searchsorted(x, X_START), np.searchsorted(x, X_TARGET)
    seg = slice(ia, ib + 1)
    integrand = np.exp(BETA * U[seg]) * inner[seg]
    return float(_trapz(integrand, x[seg]) / D)


def propagate(x0, n_steps, bias_grad=None, rng=None):
    """Vectorised overdamped Langevin; returns the full trajectory array."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x0, float).copy()
    out = np.empty((n_steps, x.size))
    amp = np.sqrt(2.0 * D * DT)
    for t in range(n_steps):
        f = -dV(x) - (bias_grad(x) if bias_grad is not None else 0.0)
        x = x + D * BETA * f * DT + amp * rng.normal(size=x.size)
        np.clip(x, XMIN, XMAX, out=x)          # reflecting walls
        out[t] = x
    return out


# --------------------------------------------------------------------------
# RKHS soft-anchor states
# --------------------------------------------------------------------------
def soft_assign(x, anchors, sigma):
    """Row-normalised Gaussian memberships Phi[i,a] (rows sum to 1)."""
    d2 = (np.asarray(x).reshape(-1, 1) - anchors.reshape(1, -1)) ** 2
    K = np.exp(-0.5 * d2 / sigma ** 2)
    rs = K.sum(axis=1, keepdims=True)
    return np.divide(K, rs, out=np.zeros_like(K), where=rs > 1e-300)


def soft_counts(x_t, x_tau, anchors, sigma):
    """C = Phi(X)^T Phi(Y) — soft transition counts between anchors."""
    return soft_assign(x_t, anchors, sigma).T @ soft_assign(x_tau, anchors, sigma)


def dham_combine(C_list, Vanchor_list, beta=BETA, eps=1e-15):
    """DHAM no-iteration combination of biased windows (soft-anchor counts)."""
    M = C_list[0].shape[0]
    numer = np.zeros((M, M))
    denom = np.zeros((M, M))
    for C, Vk in zip(C_list, Vanchor_list):
        numer += C
        n_i = C.sum(axis=1)
        dVm = Vk.reshape(1, -1) - Vk.reshape(-1, 1)          # V_j - V_i
        denom += n_i[:, None] * np.exp(-0.5 * beta * dVm)
    Mmat = np.divide(numer, denom + eps, out=np.zeros_like(numer), where=denom > eps)
    rs = Mmat.sum(axis=1, keepdims=True)
    return np.divide(Mmat, rs + eps, out=np.zeros_like(Mmat), where=rs > eps)


def mfpt_to(P, target, lag_time):
    """Absorbing MFPT (in time units) from every anchor to `target`."""
    M = P.shape[0]
    keep = [i for i in range(M) if i != target]
    A = np.eye(len(keep)) - P[np.ix_(keep, keep)]
    try:
        t = np.linalg.solve(A, np.ones(len(keep)))
    except np.linalg.LinAlgError:
        return np.full(M, np.inf)
    out = np.full(M, np.inf)
    out[keep] = t * lag_time
    out[target] = 0.0
    return out


# --------------------------------------------------------------------------
# Gaussian bias
# --------------------------------------------------------------------------
N_GAUSS, AMP_BOUND, W_BOUNDS = 4, 4.0, (0.15, 0.8)


def bias_eval(theta, x):
    a, mu, s = theta.reshape(3, -1)
    return (a[:, None] * np.exp(-0.5 * ((np.asarray(x).reshape(1, -1) - mu[:, None]) / s[:, None]) ** 2)).sum(0)


def bias_grad(theta, x):
    a, mu, s = theta.reshape(3, -1)
    xx = np.asarray(x).reshape(1, -1)
    g = a[:, None] * np.exp(-0.5 * ((xx - mu[:, None]) / s[:, None]) ** 2) * (-(xx - mu[:, None]) / s[:, None] ** 2)
    return g.sum(0)


def reweight(P, u_anchors, beta=BETA, eps=1e-15):
    """Predicted transition matrix under an extra bias u (detailed balance)."""
    du = u_anchors.reshape(1, -1) - u_anchors.reshape(-1, 1)
    Q = P * np.exp(-0.5 * beta * du)
    rs = Q.sum(axis=1, keepdims=True)
    return np.divide(Q, rs + eps, out=np.zeros_like(Q), where=rs > eps)


def reachable_from(P, src, tol=1e-12):
    """Anchors reachable from `src` following non-negligible transitions."""
    seen, stack = {src}, [src]
    while stack:
        i = stack.pop()
        for j in np.flatnonzero(P[i] > tol):
            if j not in seen:
                seen.add(int(j)); stack.append(int(j))
    return sorted(seen)


def main():
    rng = np.random.default_rng(0)
    n_iter, n_walkers, n_steps = 6, 12, 40_000
    anchors = np.linspace(XMIN, XMAX, 45)
    sigma = 1.4 * (anchors[1] - anchors[0])
    lag_time = LAG * DT

    tau_unbiased = analytic_mfpt()
    print(f"analytic unbiased MFPT            : {tau_unbiased:12.1f} time units")
    print(f"barrier {BARRIER:.1f} kcal/mol = {BARRIER/KBT:.1f} kT -- direct unbiased sampling is infeasible\n")

    theta_list = []                     # retained bias increments
    cum = lambda x: (sum(bias_eval(t, x) for t in theta_list)
                     if theta_list else np.zeros(np.size(x)))
    cum_grad = lambda x: (sum(bias_grad(t, x) for t in theta_list)
                          if theta_list else np.zeros(np.size(x)))

    C_list, V_list = [], []
    i_start = int(np.argmin(abs(anchors - X_START)))
    i_true = int(np.argmin(abs(anchors - X_TARGET)))

    for it in range(n_iter):
        # 1) propagate under the bias accumulated so far
        traj = propagate(np.full(n_walkers, X_START), n_steps,
                         bias_grad=(cum_grad if theta_list else None), rng=rng)
        xt, xtau = traj[:-LAG].ravel(), traj[LAG:].ravel()

        # 2) soft anchor memberships -> soft counts for this window
        C_list.append(soft_counts(xt, xtau, anchors, sigma))
        V_list.append(cum(anchors))

        # 3) DHAM-combine every window collected so far
        P = dham_combine(C_list, V_list)

        # 4) target = reachable anchor closest to the true target
        reach = reachable_from(P, i_start)
        i_tgt = min(reach, key=lambda i: abs(anchors[i] - X_TARGET))
        covered = anchors[i_tgt] >= X_TARGET - 1e-9

        # 5) optimise the next bounded increment against this model
        def objective(th):
            t = mfpt_to(reweight(P, bias_eval(th, anchors)), i_tgt, lag_time)[i_start]
            return np.log(t) if np.isfinite(t) and t > 0 else 1e3

        bounds = ([(-AMP_BOUND, AMP_BOUND)] * N_GAUSS
                  + [(XMIN, XMAX)] * N_GAUSS + [W_BOUNDS] * N_GAUSS)
        best, best_f = None, np.inf
        for _ in range(6):
            th0 = np.concatenate([rng.uniform(-1, 1, N_GAUSS),
                                  rng.uniform(XMIN, XMAX, N_GAUSS),
                                  rng.uniform(*W_BOUNDS, N_GAUSS)])
            r = minimize(objective, th0, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 120})
            if r.fun < best_f:
                best, best_f = r.x, r.fun
        theta_list.append(best)

        tau_now = analytic_mfpt(cum)
        flag = "" if covered else f"  [target not yet sampled; using x={anchors[i_tgt]:+.2f}]"
        print(f"[iter {it}] anchors reached {len(reach):3d}/{len(anchors)}   "
              f"exact MFPT under bias = {tau_now:10.1f}{flag}")

    tau_final = analytic_mfpt(cum)
    print(f"\nanalytic unbiased MFPT            : {tau_unbiased:12.1f}")
    print(f"analytic MFPT under final bias    : {tau_final:12.1f}")
    print(f"speedup                           : {tau_unbiased / tau_final:12.1f}x")


if __name__ == "__main__":
    main()
