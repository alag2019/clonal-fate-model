"""Do stem cells of a (simulated) inflamed tissue renew more often than they are lost?"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from clonal_fate import NAMES, clone_distribution, fit, simulate

DAYS = (4, 8, 14)
CASES = {"balanced tissue": (0.35, 0.12, 0.12, 0.30, 0.20), "expanding tissue": (0.60, 0.28, 0.10, 0.30, 0.20)}


def groups(p, seed):
    """Surviving clones of 400 labelled cells per day, as an experiment would count them."""
    out = []
    for i, d in enumerate(DAYS):
        n = simulate(p, d, 400, seed + i)
        k = n.sum(1) > 0
        out.append((d, n[k, 0] + n[k, 1], n[k, 2]))
    return out


def job(a):
    return fit(groups(CASES[a[0]], a[1]), (0.4, 0.15, 0.15, 0.3, 0.3), a[2])


if __name__ == "__main__":
    J = [(c, 10 * i, b) for i, c in enumerate(CASES) for b in (False, True)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        R = dict(zip(J, ex.map(job, J)))
    for i, c in enumerate(CASES):
        (p, L, _), (_, L0, _) = R[c, 10 * i, False], R[c, 10 * i, True]
        print(f"{c}: 2*log-likelihood gain of unequal fates {2*(L-L0):.1f} (above 3.84: pR differs from pX at the 5 % level)")
        print("   " + "  ".join(f"{n} {v:.3f} (true {t:.3f})" for n, v, t in zip(NAMES, p, CASES[c])))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
        for i, (a, d) in enumerate(zip(ax, DAYS)):
            for j, (c, col) in enumerate(zip(CASES, ("tab:blue", "tab:red"))):
                b = groups(CASES[c], 10 * j)[i][1]; h = np.bincount(b, minlength=60) / b.size
                P = clone_distribution(R[c, 10 * j, False][0], d, 60, 60); q = P.sum(1); q[0] -= P[0, 0]; q /= 1 - P[0, 0]
                a.plot(h[:16], "o", color=col, ms=4); a.plot(q[:16], color=col, label=c)
            a.set(xlabel="basal cells per clone", title=f"day {d}", yscale="log", ylim=(1e-3, 1))
        ax[0].set_ylabel("fraction of surviving clones"); ax[0].legend(); fig.tight_layout(); fig.savefig("example.png", dpi=130)
    except ImportError:
        print("matplotlib not installed: no figure")
