"""Checks against exact birth-death results, mean values and direct simulation."""
import numpy as np
from clonal_fate import clone_distribution, fit, generating_function, simulate

p, t = (0.5, 0.2, 0.2, 0.3, 0.25), 9.0
one = np.ones(1)
S0 = generating_function(p, t, 0 * one, one, one, 0.02)[0][0].real     # stem cells alone: critical birth-death process
assert abs(S0 - 0.5 * 0.2 * t / (1 + 0.5 * 0.2 * t)) < 1e-6, S0
q, r = (0.5, 0.3, 0.1, 0.3, 0.25), 0.3 / 0.1                            # growing: exact extinction probability
E = np.exp(0.5 * 0.2 * t); assert abs(generating_function(q, t, 0 * one, one, one, 0.02)[0][0].real - (E - 1) / (r * E - 1)) < 1e-6
P = clone_distribution(p, t, 70, 60)
assert abs(P.sum() - 1) < 1e-3 and P.min() > -1e-6, (P.sum(), P.min())
n = simulate(p, t, 40_000, 1)
b, c = n[:, 0] + n[:, 1], n[:, 2]
assert abs(n[:, 0].mean() - 1) < 0.03, "stem cell number constant on average"
mB = 0.5 / 0.3 * (1 - np.exp(-0.3 * t)); assert abs(n[:, 1].mean() / mB - 1) < 0.03, "mean number of B cells"
H = np.histogram2d(b, c, [np.arange(7) - 0.5] * 2)[0] / len(b)
assert np.all(np.abs(H - P[:6, :6]) < 5 * np.sqrt(np.maximum(P[:6, :6], 1e-5) / len(b)) + 1e-5), "distribution against simulation"
n = simulate(q, 7, 1500, 2); k = n.sum(1) > 0
f = fit([(7.0, n[k, 0] + n[k, 1], n[k, 2])], (0.4, 0.2, 0.15, 0.4, 0.3))[0]
assert f[1] > f[2] and abs(f[0] * (f[1] - f[2]) - 0.1) < 0.05, ("net renewal", f)
print("PASS clonal-fate-model")
