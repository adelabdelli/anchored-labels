"""Compares the files in results/ with the numbers printed in the paper, and with the original Kaggle run."""
import numpy as np, pandas as pd

read = lambda n: pd.read_csv(f"results/{n}.csv")
R, M, HA, T, H, S, D, G, E = map(read, ("radiologists", "radiologists_majority", "haiid", "approval_rates", "hypotheses", "sample_size", "loss_by_data", "approval_by_gain", "network_errors"))
X, K = read("experiment"), pd.read_csv("kaggle_run/final_results.csv")
total, failed = 0, []


def same(name, computed, paper):
    """The computed value must round to the printed one (as many decimals as printed)."""
    global total
    for i, (c, p) in enumerate(zip(np.atleast_1d(computed), paper.split(), strict=True)):
        total += 1
        half = .5 * 10. ** -len(p.partition(".")[2])
        if abs(float(c) - float(p)) > half + 1e-6:
            failed.append(f"{name} [{i}]: computed {float(c):.4f}, paper {p}")


# Same rows as the original run. In the settings where r follows the confidence of the old model, small differences are expected:
# the original run ordered images with equal confidence in a way that depends on the processor; the code here uses a fixed order.
text = ["data", "old", "new", "reader"]
num = [c for c in K.columns if c not in text]
assert X.shape == K.shape and (X[text] == K[text]).all().all() and (X[num].isna() == K[num].isna()).all().all()
diff, conf = (X[num] - K[num]).abs().max(axis=1), X.reader.str.contains("confidence")
exact = diff[~conf].max() < 1e-9 and diff[conf].max() <= .02 + 1e-9       # .02 = 2 of the 100 repeats
print(f"compared with the original run: largest difference {diff[~conf].max():.1g} in {(~conf).sum()} rows; "
      f"{diff[conf].max():.3f} in the {conf.sum()} rows where r follows the confidence")

# Section 4
main = R[R.analysis.str.startswith("main")].set_index(["cut", "measure"])[["value", "low", "high"]]
for cut, rows in {.3: {"reference gain": "3.63 2.66 4.58", "blind gain": "2.49 1.89 3.12", "influenced gain": "0.95 0.37 1.51", "bias": "-1.54 -1.97 -1.15", "repeats mistake, difference": "8.6 6.5 10.5"},
                  .5: {"reference gain": "-0.09 -0.85 0.71", "blind gain": "-0.19 -0.62 0.25", "influenced gain": "-1.09 -1.53 -0.68", "bias": "-0.90 -1.26 -0.53", "repeats mistake, difference": "8.6 5.2 12.0"}}.items():
    for m, p in rows.items():
        same(f"radiologists {cut} {m}", main.loc[(cut, m)], p)
v = main.value
same("old model error", v[.3, "old model error"], "7.9")
same("repeats, cut 0.3", [v[.3, "repeats mistake, blind"], v[.3, "repeats mistake, saw AI"]], "33.4 41.9")
same("repeats, cut 0.5", [v[.5, "repeats mistake, blind"], v[.5, "repeats mistake, saw AI"]], "50.5 59.1")
same("parts of the bias", [v[.3, "bias from helpful flips"], v[.3, "bias from harmful flips"]], "-1.09 -0.45")
b = R[R.measure == "bias"]
same("range of the bias", [b.value.max(), b.value.min(), (b.high < 0).sum()], "-0.86 -2.02 10")
m = M[M.cut == .3].set_index(["saw_ai", "readers"]).gain
same("majority of 1 and 7", [m["no", 1], m["no", 7], m["yes", 1], m["yes", 7]], "2.49 3.35 0.95 1.29")
h = HA.set_index("task")
same("HAIID skin", h.loc["skin images", ["cases", "switched", "people"]].to_numpy(), "46 0 20")
o = h.drop("skin images").iloc[0]
same("HAIID other tasks", [o.cases, 100 * o.switched / o.cases], "1767 36.6")

# Section 5
t = T.set_index(["updates", "labels"])
for m, p in {"influenced labels": "63.5 30.6 11.0 0.9 38.6 9.0 36.1", "influenced, 2x images": "79.0 43.3 15.4 1.1 52.3 13.0 48.7", "influenced, 3 readers": "63.5 58.6 45.1 10.0 58.7 36.4 54.8",
             "random blind re-read": "21.0 20.7 21.6 21.0 21.2 19.7 19.9", "formula correction": "67.6 57.1 48.4 31.8 63.5 96.2 98.5", "half of the flips": "59.6 56.5 55.0 50.8 57.5 49.3 51.6",
             "blind flips, 1 reader": "63.5 63.7 64.3 63.3 63.6 61.4 61.3", "blind flips, 3 readers": "63.5 63.7 64.3 63.3 63.6 63.3 63.1"}.items():
    same(f"approval, {m}", t.loc[("good updates", m)], p)
same("wrong approvals", [t.loc[("not better", m)].max() for m in t.loc["not better"].index], "0.4 0.3 0.4 0.9 48.4 0.4 0.5 0.5")
same("wrong approvals, formula correction, readers err", t.loc[("not better", "formula correction")].iloc[-2:], "38.1 48.4")
same("wrong approvals near a tie, 3 blind readers", t.loc[("not better, within 0.5 point", "blind flips, 3 readers")].max(), "2.9")
g = X[(X.true >= .5) & (X.reader == "r=0.1")]
same("numbers of updates", [len(X) / 7, len(g), ((X.true <= 0) & (X.reader == "r=0.1")).sum(), len(E)], "562 247 283 240")
same("flips; expected gain below zero", [g.churn.mean(), 100 * (g.formula < 0).mean()], "19.3 55.5")
same("gain 0.5-1 point", G.iloc[0][["influenced labels", "blind flips, 1 reader"]], "0.5 21.6")
a, three = H.iloc[0], H[H.selection == "all three rules"].iloc[0]
same("H1", a[["loss", "loss_low", "loss_high"]], "52.9 50.7 55.1")
same("H1 by data set", [D.loss.min(), D.loss.max()], "47.3 56.7")
same("H2", a.formula_error, "0.011")
same("H4", [a.recovered_min, a.recovered_max, a.wrong_half], "61 83 0.4")
same("H1, nine other analyses", [H.loss[1:].min(), H.loss[1:].max()], "49.9 54.8")
same("all three rules", three[["good_updates", "influenced", "blind", "loss", "loss_low", "loss_high"]], "120 19.4 70.1 50.9 45.9 56.0")
e = E[(E.data == "skin") & E.network.str.startswith("efficientnet")].groupby("network").error.mean()
same("EfficientNet on skin", [e.min(), e.max(), E[E.data == "skin"].commonest_class_error.mean()], "33.2 42.2 33.3")
passes = (H[["H1", "H2", "H3", "H4"]] == "PASS").all().all()
print("H1-H4 pass in all ten analyses:", passes)

# Section 6
same("images", S.images, "24729 6181 1544 685 49459 12364 3090 1372")
same("blind readings", S.blind_readings, "2473 618 154 68 9892 2473 618 274")
same("reversal", S.reversal_point, "4.8 9.1 16.7 23.1 2.4 4.8 9.1 13.0")
same("power", [S.exact_test_power.min(), S.exact_test_power.max()], "77 80")

print(f"{total - len(failed)} of {total} numbers agree with the paper")
print("\n".join(failed))
if failed or not exact or not passes:
    raise SystemExit(1)
