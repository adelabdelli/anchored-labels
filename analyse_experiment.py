"""Section 5: approval rates, the four hypotheses H1-H4, and the analyses without weak networks.

H1-H4 and their limits were written down before the experiment was run. The analyses without weak networks were chosen after seeing the results.
"""
import numpy as np, pandas as pd
from simulate_readers import METHODS, READERS

INF, HALF, BLIND, BLIND3 = "influenced labels", "half of the flips", "blind flips, 1 reader", "blind flips, 3 readers"
R, Z = pd.read_csv("results/experiment.csv"), np.load("data/bank.npz")

# Error of every network, and of always answering the commonest class
rows = []
for s, d in dict.fromkeys(tuple(k.split("|")[:2]) for k in Z.files):
    y = Z[f"{s}|{d}|y"]
    rows += [[int(s), d, n, 100 * (p != y).mean(), 100 - 100 * np.bincount(y).max() / len(y)] for n, p in zip(Z[f"{s}|{d}|names"], Z[f"{s}|{d}|pred"])]
E = pd.DataFrame(rows, columns=["seed", "data", "network", "error", "commonest_class_error"])
E.to_csv("results/network_errors.csv", index=False)

# Table of approval rates
good, bad = R[R.true >= .5], R[R.true <= 0]
rate = lambda x: 100 * x.groupby("reader")[METHODS].mean().loc[list(READERS)].T
T = pd.concat({"good updates": rate(good), "not better": rate(bad), "not better, within 0.5 point": rate(bad[bad.true > -.5])}, names=["updates", "labels"])
T.to_csv("results/approval_rates.csv")
print(T.round(1).to_string())
q = good[good.reader == "r=0.1"]
print("\ngood updates", len(q), "| not better", (bad.reader == "r=0.1").sum(), "| flips on good updates %.1f%%" % q.churn.mean(),
      "| expected measured gain below zero at r=0.1: %.1f%%" % (100 * (q.formula < 0).mean()))
size = 100 * q.groupby(pd.cut(q.true, [.499, 1, 2, 3.001], labels=["0.5-1", "1-2", "2-3"]), observed=True)[[INF, HALF, BLIND]].mean()
size.to_csv("results/approval_by_gain.csv")
print("\nby size of the true gain (points), r=0.1\n", size.round(1).to_string())


def loss(x, B=5000):
    """Points of approval lost by influenced labels, with an interval from resampling whole (data set, seed) groups."""
    g = (100 * (x[BLIND] - x[INF])).groupby([x.data, x.seed]).mean().to_numpy()
    r = np.random.default_rng(0)
    return g.mean(), *np.percentile(g[r.integers(0, len(g), (B, len(g)))].mean(1), [2.5, 97.5])


# H1-H4, for all networks and for nine other selections
better = E.assign(edge=E.commonest_class_error - E.error).set_index(["seed", "data", "network"]).edge
edge = np.minimum(*(better.reindex(pd.MultiIndex.from_frame(R[["seed", "data", c]])).to_numpy() for c in ("old", "new")))
(old, old_n), (new, new_n) = (R[c].str.split("/", expand=True).to_numpy().T for c in ("old", "new"))
no_eff, no_500, strong = (old != "efficientnet_b0") & (new != "efficientnet_b0"), (old_n != "500") & (new_n != "500"), edge >= 5
SELECTIONS = {"all networks (planned)": np.ones(len(R), bool), "networks at least 5 points better than the commonest class": strong, "no EfficientNet": no_eff,
              "no network trained on 500 images": no_500, "all three rules": strong & no_eff & no_500, "same network type": old == new,
              **{f"without {d}": (R.data != d).to_numpy() for d in ("skin", "blood", "tissue", "CT organs")}}
rows = []
for name, keep in SELECTIONS.items():
    x = R[keep]
    g, b = x[x.true >= .5], x[x.true <= 0]
    q = g[g.reader == "r=0.1"]
    l, lo, hi = loss(q)
    by = q.groupby("data")[[INF, BLIND]].mean()
    exact = x[~x.reader.str.contains("err")]
    h2 = (exact.pool_gain - exact.formula).abs().mean()
    h3 = 100 * b[b.reader.str.contains("err")][BLIND3].mean()
    recovered, wrong = [], []
    for reader in [r for r in READERS if r.startswith("r=0.1")]:
        u = g[g.reader == reader][[INF, HALF, BLIND]].mean()
        recovered.append(100 * (u[HALF] - u[INF]) / (u[BLIND] - u[INF]))
        wrong.append(100 * b[b.reader == reader][HALF].mean())
    ok = [l >= 10 and lo > 0 and (by[BLIND] > by[INF]).all(), h2 <= .1, h3 <= 5, min(recovered) >= 50 and max(wrong) <= 5]
    rows.append([name, len(q), 100 * q[INF].mean(), 100 * q[BLIND].mean(), l, lo, hi, h2, h3, min(recovered), max(recovered), max(wrong), *("PASS" if o else "FAIL" for o in ok)])
H = pd.DataFrame(rows, columns=["selection", "good_updates", "influenced", "blind", "loss", "loss_low", "loss_high", "formula_error", "wrong_3_blind",
                                "recovered_min", "recovered_max", "wrong_half", "H1", "H2", "H3", "H4"])
H.to_csv("results/hypotheses.csv", index=False)
print("\n", H.round(2).to_string(index=False))
by_data = pd.DataFrame({d: loss(x) for d, x in good[good.reader == "r=0.1"].groupby("data")}, index=["loss", "low", "high"]).T
by_data.to_csv("results/loss_by_data.csv")
print("\nloss by data set\n", by_data.round(1).to_string())
