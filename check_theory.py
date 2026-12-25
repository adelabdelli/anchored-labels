"""Numerical check of the statements of Section 3 on simulated images. Stops with an error if one fails."""
import numpy as np
from anchored_labels import expected_measured_gain

rng, n, C = np.random.default_rng(0), 2_000_000, 5
y, hard = rng.integers(0, C, n), rng.random(n)                           # harder images make the mistakes of both models related
wrong = lambda: (y + rng.integers(1, C, n)) % C
o, w = np.where(rng.random(n) < .25 * hard, wrong(), y), np.where(rng.random(n) < .1 * hard, wrong(), y)
w = np.where((o != y) & (rng.random(n) < .3), o, w)                      # mistakes that both models share
gain = lambda lab: (w == lab).mean() - (o == lab).mean()
G, c = gain(y), (o != w).mean()
helpful, harmful, neutral = ((o != y) & (w == y)).mean(), ((o == y) & (w != y)).mean(), ((o != y) & (w != y) & (o != w)).mean()


def check(text, ok):
    print("ok  " if ok else "FAIL", text)
    if not ok:
        raise SystemExit(1)


check("churn = helpful + harmful + neutral flips; gain = helpful - harmful", abs(c - helpful - harmful - neutral) < 1e-12 and abs(G - helpful + harmful) < 1e-12)
for name, r in (("r equal for all images", np.full(n, .12)), ("r larger on hard images", .3 * hard)):
    lab = np.where((o != y) & (rng.random(n) < r), o, y)
    m, f = gain(lab), expected_measured_gain(o, w, y, r)
    check(f"{name}: measured gain {100 * m:.3f}, theorem {100 * f:.3f}, true gain {100 * G:.3f} points", abs(m - f) < 1e-3 and m <= G)
    check("  blind labels on the flips alone give the true gain", abs(gain(np.where(o != w, y, lab)) - G) < 1e-12)
r = .5 * hard + .25 * (hard > .7)                                        # some images persuade most readers
limit = gain(np.where((o != y) & (r > .5), o, y))
g = [gain(np.where((o != y) & (rng.binomial(k, r) > k / 2), o, y)) for k in (1, 3, 9, 51)]
check(f"majority of 1, 3, 9, 51 influenced readers: {', '.join(f'{100 * v:.2f}' for v in g)}; limit {100 * limit:.2f}, true {100 * G:.2f}", abs(g[-1] - limit) < 1e-3 and limit < G)
est = []
for _ in range(4000):                                                    # blind labels on half of the flips: right on average
    i = rng.integers(0, n, 2000)
    Y, O, W = y[i], o[i], w[i]
    lab = np.where((O != Y) & (rng.random(2000) < .5 * hard[i]), O, Y)
    k = np.flatnonzero(O != W)
    z = lambda l: (W[k] == l[k]) * 1. - (O[k] == l[k])
    half = rng.permutation(len(k))[:len(k) // 2]
    est.append((z(lab).sum() + len(k) * (z(Y) - z(lab))[half].mean()) / 2000)
se = np.std(est) / np.sqrt(len(est))
check(f"half of the flips: mean estimate {100 * np.mean(est):.3f} +- {100 * se:.3f}, true gain {100 * G:.3f}", abs(np.mean(est) - G) < 3 * se)
