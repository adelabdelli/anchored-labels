"""Section 4: what radiologists do when they see the answer of an AI (Collab-CXR), and the skin-image study (HAIID).

Old model = the AI. New model = a separate panel of radiologists (stand-in). Reference = ten other radiologists who did not see the AI.
"""
import numpy as np, pandas as pd
from scipy.stats import binom

KEY, CUTS, B = ["patient_id", "pathology"], (.3, .5), 1000
COLUMNS = KEY + ["design", "treatment", "probability", "with_ai", "alg_pred", "group_ground_truth", "gt_average_us", "gt_average_vietnam", "uid_clean"]

d = pd.read_csv("data/collab_cxr.txt.gz", sep="\t", usecols=COLUMNS, low_memory=False)
d = d[d.alg_pred.notna() & ~d.pathology.isin(["106_abnormal", "78_support_device_hardware"])]
readings = d[(~d.group_ground_truth) & (d.treatment != "warmup")]
pairs = d.groupby(KEY).agg(ai=("alg_pred", "first"), reference=("gt_average_us", "first"), panel=("gt_average_vietnam", "first"))
pairs["panel_design2"] = readings[(readings.design == 2) & ~readings.with_ai].groupby(KEY).probability.mean()
main = readings[readings.design != 2]
count = main.groupby(KEY + ["with_ai"]).size().unstack()
print("cases", main.patient_id.nunique(), "findings", main.pathology.nunique(), "image-finding pairs", len(pairs), "median readings per pair", count.median().to_dict())


def table(labels, new_model):
    """One row per image-finding pair: the shares of positive readings without (no) and with (yes) the AI."""
    share = labels.assign(y=labels.probability > .5).groupby(KEY + ["with_ai"]).y.mean().unstack()
    return pairs[["ai", "reference", new_model]].rename(columns={new_model: "new"}).join(share.rename(columns={False: "no", True: "yes"})).dropna()


def patient_weights(x, rng):
    """Bootstrap: patients are drawn again, all findings of a patient stay together."""
    people, code = np.unique(x.index.get_level_values(0), return_inverse=True)
    n = len(people)
    return np.array([np.bincount(rng.integers(0, n, n), minlength=n)[code] for _ in range(B)], float)


def interval(value, weights):
    draws = weights @ value / weights.sum(1)
    return np.percentile(draws, [2.5, 97.5])


rng, rows = np.random.default_rng(0), []
ANALYSES = {"main: designs 1 and 3": (main, "panel"), "new model from blind readers of design 2": (main, "panel_design2"),
            "design 1 only": (readings[readings.design == 1], "panel"), "design 3 only": (readings[readings.design == 3], "panel"),
            "design 2 only": (readings[readings.design == 2], "panel")}
for name, (labels, new_model) in ANALYSES.items():
    x = table(labels, new_model)
    for cut in CUTS:
        O, T, N = (x.ai > cut).to_numpy(), (x.reference > .5).to_numpy(), (x.new > .5).to_numpy()
        no, yes = x.no.to_numpy(), x.yes.to_numpy()
        W, wrong = patient_weights(x, rng), O != T
        sign = np.where(N, 1., -1.) * (N != O)                            # contribution to the gain when the label is positive
        measures = {"reference gain": sign * (2. * T - 1), "blind gain": sign * (2 * no - 1), "influenced gain": sign * (2 * yes - 1), "bias": 2 * sign * (yes - no)}
        for m, v in measures.items():
            rows.append([name, cut, m, 100 * v.mean(), *(100 * interval(v, W))])
        repeat = {"repeats mistake, blind": np.where(O, no, 1 - no), "repeats mistake, saw AI": np.where(O, yes, 1 - yes)}
        repeat["repeats mistake, difference"] = repeat["repeats mistake, saw AI"] - repeat["repeats mistake, blind"]
        for m, v in repeat.items():
            rows.append([name, cut, m, 100 * v[wrong].mean(), *(100 * interval(v[wrong], W[:, wrong]))])
        rows.append([name, cut, "old model error", 100 * wrong.mean(), np.nan, np.nan])
        for m, flips in (("bias from helpful flips", wrong & (N == T)), ("bias from harmful flips", ~wrong & (N != T))):
            rows.append([name, cut, m, 100 * (2 * sign * (yes - no))[flips].sum() / len(x), np.nan, np.nan])
R = pd.DataFrame(rows, columns=["analysis", "cut", "measure", "value", "low", "high"])

# Majority of k readers, and the interval of the reference gain, main analysis
x, rows = table(main, "panel"), []
W, N = patient_weights(x, np.random.default_rng(0)), (x.new > .5).to_numpy()
for cut in CUTS:
    sign = np.where(N, 1., -1.) * (N != (x.ai > cut).to_numpy())
    here = (R.analysis == "main: designs 1 and 3") & (R.cut == cut) & (R.measure == "reference gain")
    R.loc[here, ["low", "high"]] = 100 * interval(sign * (2 * (x.reference > .5).to_numpy() - 1), W)
    for k in (1, 3, 5, 7):
        for arm in ("no", "yes"):
            v = sign * (2 * binom.sf(k // 2, k, x[arm].to_numpy()) - 1)
            rows.append([cut, k, arm, 100 * v.mean(), *(100 * interval(v, W))])
R.to_csv("results/radiologists.csv", index=False)
pd.DataFrame(rows, columns=["cut", "readers", "saw_ai", "gain", "low", "high"]).to_csv("results/radiologists_majority.csv", index=False)
print(R[R.analysis.str.startswith("main")].round(2).to_string(index=False))

# HAIID: people who were right, then received wrong advice from an AI: how often did they change to the wrong answer?
h = pd.read_csv("data/haiid.csv", low_memory=False)
h = h[(h.advice_source == "ai") & (h.advice < 0) & (h.response_1 > 0) & (h.response_2 != 0)]
h = h.assign(task=np.where(h.task_name == "dermatology", "skin images", "other tasks (art, cities, sarcasm, census)"), switched=h.response_2 < 0)
h = h.groupby("task").agg(cases=("switched", "size"), switched=("switched", "sum"), people=("participant_id", "nunique")).reset_index()
h.to_csv("results/haiid.csv", index=False)
print("\nHAIID, right answers followed by wrong advice\n", h.to_string(index=False))
