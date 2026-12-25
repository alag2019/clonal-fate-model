"""Stochastic stem-cell fate model: exact clone-size distributions, simulation and fitting.

S -> S+S (probability pR), S+B (pA) or B+B (pX) at rate lam; B -> C at rate kB; C is shed at rate kC.
S stem cell, B committed basal cell, C suprabasal cell. Observed: basal = S+B, suprabasal = C.
"""
import numpy as np
from scipy.optimize import minimize

NAMES = ("lam", "pR", "pX", "kB", "kC")


def generating_function(p, t, zS, zB, zC, dt=0.05):
    """E[zS^S zB^B zC^C] at time t for clones that start from one S cell and from one B cell."""
    lam, pR, pX, kB, kC = p
    pA = 1 - pR - pX
    n = max(1, int(np.ceil(t / min(dt, 0.25 / max(lam, kB, kC)))))
    h = t / n
    y = np.array(np.broadcast_arrays(zS, zB, zC), complex)

    def f(y):
        S, B, C = y
        return np.array([lam * (pR * S * S + pA * S * B + pX * B * B - S), kB * (C - B), kC * (1 - C)])

    for _ in range(n):
        k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y[0], y[1]


def clone_distribution(p, t, nb=40, nc=40, rho=1.0):
    """Probability P[basal, suprabasal] at time t, sizes 0..nb-1 and 0..nc-1.

    rho is the chance that the labelled founder was a stem cell (otherwise a B cell). P[0, 0]
    is the chance that the clone has died out. nb and nc must exceed the largest clones.
    """
    ax = []
    for n in (nb, nc):
        r = 10**(-4 / n)                                          # damping: aliasing error about 1e-4 of the far tail
        ax.append((r, r * np.exp(2j * np.pi * np.arange(n) / n)))
    zb, zc = np.meshgrid(ax[0][1], ax[1][1], indexing="ij")
    gS, gB = generating_function(p, t, zb, zb, zc)
    P = np.fft.fft2(rho * gS + (1 - rho) * gB).real / (nb * nc)
    return P / ax[0][0]**np.arange(nb)[:, None] / ax[1][0]**np.arange(nc)


def simulate(p, t, clones, seed=0, rho=1.0):
    """Direct stochastic simulation; returns S, B, C (one row per clone) at time t."""
    rng = np.random.default_rng(seed)
    lam, pR, pX, kB, kC = p
    n = np.zeros((clones, 3), int)
    first = rng.random(clones) < rho
    n[first, 0], n[~first, 1] = 1, 1
    left = np.full(clones, float(t))
    act = np.arange(clones)
    while act.size:
        a = n[act] * np.array([lam, kB, kC])
        tot = a.sum(1)
        with np.errstate(divide="ignore"):
            dt = -np.log(1 - rng.random(act.size)) / tot
        go = dt < left[act]
        act, a, tot, dt = act[go], a[go], tot[go], dt[go]
        left[act] -= dt
        u = rng.random(act.size) * tot
        div, dif = u < a[:, 0], (u >= a[:, 0]) & (u < a[:, 0] + a[:, 1])
        v = rng.random(act.size)
        change = np.where(div[:, None], np.where((v < pR)[:, None], [1, 0, 0], np.where((v < pR + pX)[:, None], [-1, 2, 0], [0, 1, 0])),
                          np.where(dif[:, None], [0, -1, 1], [0, 0, -1]))
        n[act] += change
    return n


def log_likelihood(p, groups, rho=1.0):
    """Log-likelihood of surviving clones; groups = list of (time, basal, suprabasal) arrays."""
    L = 0.0
    for t, b, c in groups:
        P = clone_distribution(p, t, b.max() + 12, c.max() + 12, rho)
        L += np.log(np.maximum(P[b, c], 1e-12) / (1 - P[0, 0])).sum()
    return L


def fit(groups, start, balanced=False, rho=1.0):
    """Maximum-likelihood parameters (order NAMES).

    balanced=True forces pR = pX, i.e. a stem-cell number that is constant on average.
    Returns parameters, log-likelihood and number of free parameters.
    """
    def unpack(u):
        sym = 1 / (1 + np.exp(-u[1]))
        bias = 0.0 if balanced else np.tanh(u[4])
        return np.exp(u[0]), sym * (1 + bias) / 2, sym * (1 - bias) / 2, np.exp(u[2]), np.exp(u[3])

    s = start[1] + start[2]
    u0 = [np.log(start[0]), np.log(s / (1 - s)), np.log(start[3]), np.log(start[4])] + ([] if balanced else [np.arctanh((start[1] - start[2]) / s)])
    r = minimize(lambda u: -log_likelihood(unpack(u), groups, rho), u0, method="Nelder-Mead", options=dict(xatol=2e-3, fatol=2e-2, maxiter=500))
    return np.array(unpack(r.x)), -float(r.fun), len(u0)
