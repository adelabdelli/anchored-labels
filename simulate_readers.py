"""Section 5: real answers of the networks, simulated readers, eight ways to obtain labels. No GPU.

Input data/bank.npz, output results/experiment.csv. The random seeds are fixed, so the output is the same on every run.

    python simulate_readers.py [--bank FILE] [--out FILE] [--workers N]
"""
import argparse, itertools, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from anchored_labels import (blind_reader, expected_measured_gain, formula_correction, half_of_the_flips, influenced_reader,
                             majority_of_three, sign_test)

N_TEST, REPEATS, AUDIT, MAX_GAIN = 2000, 100, 400, 3                     # images per decision, repeats, audit images, largest gain (points)
# name: (mean chance r of accepting an old mistake, does r grow with the confidence of the old model?, reading error of every reader)
READERS = {"no influence": (0, False, 0), "r=0.05": (.05, False, 0), "r=0.1": (.1, False, 0), "r=0.2": (.2, False, 0),
           "r=0.1, follows confidence": (.1, True, 0), "r=0.1, readers err 5%": (.1, False, .05),
           "r=0.1, follows confidence, err 5%": (.1, True, .05)}
METHODS = ["influenced labels", "influenced, 2x images", "influenced, 3 readers", "random blind re-read", "formula correction",
           "half of the flips", "blind flips, 1 reader", "blind flips, 3 readers"]


def one_decision(O, W, y, R, error, C, rng):
    """One approval decision with each method. The order of the random draws is fixed: changing it changes the results slightly."""
    i = rng.integers(0, len(y), N_TEST)
    o, w, t, r = O[i], W[i], y[i], R[i]
    flip = o != w
    seen = [influenced_reader(t, o, r, error, C, rng) for _ in range(3)]
    blind = [blind_reader(t, error, C, rng) for _ in range(3)]
    j = rng.integers(0, len(y), 2 * N_TEST)
    few = rng.choice(N_TEST, max(1, flip.sum()), replace=False)
    audit = rng.choice(N_TEST, AUDIT, replace=False)
    corrected_ok, corrected_gain = formula_correction(o, w, seen[0], audit, blind[0][audit])
    return (sign_test(o, w, seen[0]),
            sign_test(O[j], W[j], influenced_reader(y[j], O[j], R[j], error, C, rng)),
            sign_test(o, w, majority_of_three(*seen)),
            sign_test(o[few], w[few], blind[0][few]),
            corrected_ok,
            half_of_the_flips(o, w, seen[0], blind[0], rng),
            sign_test(o, w, np.where(flip, blind[0], seen[0])),
            sign_test(o, w, np.where(flip, majority_of_three(*blind), seen[0])),
            100 * ((w == seen[0]).mean() - (o == seen[0]).mean()), corrected_gain)


def one_group(job):
    """All updates between the 12 networks of one data set and seed."""
    seed, data, names, pred, conf, y, C = job
    rng, rows = np.random.default_rng(900 + seed), []
    for a, b in itertools.permutations(range(len(names)), 2):
        O, W = pred[a], pred[b]
        gain, churn = 100 * ((W == y).mean() - (O == y).mean()), 100 * (O != W).mean()
        if abs(gain) > MAX_GAIN:
            continue
        rank = conf[a].argsort(kind="stable").argsort() / len(y)            # stable: equal confidences get the same order on every computer
        for reader, (r, by_confidence, error) in READERS.items():
            R = 2 * r * rank if by_confidence else np.full(len(y), r)
            res = [one_decision(O, W, y, R, error, C, rng) for _ in range(REPEATS)]
            pool = np.mean([100 * ((W == l).mean() - (O == l).mean()) for l in (influenced_reader(y, O, R, error, C, rng) for _ in range(200))])
            rows.append([seed, data, names[a], names[b], reader, gain, churn, 100 * expected_measured_gain(O, W, y, R), *np.nanmean(res, 0), pool])
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/bank.npz")
    ap.add_argument("--out", default="results/experiment.csv")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    Z = np.load(args.bank)
    groups = list(dict.fromkeys(tuple(k.split("|")[:2]) for k in Z.files))
    jobs = [(int(s), d, *(Z[f"{s}|{d}|{k}"] for k in ("names", "pred", "conf", "y")), int(Z[f"{s}|{d}|C"])) for s, d in groups]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for job, r in zip(jobs, ex.map(one_group, jobs)):
            rows += r
            print("done: seed", job[0], job[1], flush=True)
    columns = ["seed", "data", "old", "new", "reader", "true", "churn", "formula", *METHODS, "measured", "G_corrected", "pool_gain"]
    pd.DataFrame(rows, columns=columns).to_csv(args.out, index=False)
    print("wrote", args.out, len(rows), "rows")
