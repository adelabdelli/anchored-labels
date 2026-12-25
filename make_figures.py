"""The two figures of the paper, from the files in results/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
BLUE, ORANGE, GREEN, VIOLET, GREY, LIGHT = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#52514e", "#e1e0d9"


def save(fig, name):
    fig.savefig(f"results/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"results/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# Radiologists
R, M = pd.read_csv("results/radiologists.csv"), pd.read_csv("results/radiologists_majority.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.32))
names = ["Main: designs 1 and 3", "New model from blind\nreaders of design 2", "Design 1 only", "Design 3 only", "Design 2 only"]
for cut, off, marker, fill in ((.3, -.15, "o", ORANGE), (.5, .15, "s", "white")):
    x = R[(R.measure == "bias") & (R.cut == cut)]
    for i, r in enumerate(x.itertuples()):
        a.plot([r.low, r.high], [i + off] * 2, color=ORANGE, lw=1.5)
        a.plot(r.value, i + off, marker, color=ORANGE, mfc=fill, ms=6.5, label=f"AI cut-off {cut}" if i == 0 else None)
a.axvline(0, color=GREY, lw=1)
a.set(yticks=range(5), yticklabels=names, xlim=(-2.8, .25), xlabel="Change in measured gain when readers\nsaw the AI (points)")
a.invert_yaxis()
a.tick_params(axis="y", length=0)
a.set_title("A. Bias in all analyses", loc="left", fontsize=9)
a.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.35, -.27), handletextpad=.2, columnspacing=1)
for arm, color, off, label, down in (("no", BLUE, -.12, "did not see\nthe AI", 0), ("yes", ORANGE, .12, "saw the AI", .45)):
    x = M[(M.cut == .3) & (M.saw_ai == arm)]
    b.errorbar(x.readers + off, x.gain, [x.gain - x.low, x.high - x.gain], fmt="o-", color=color, lw=2, ms=6.5, mec="white", elinewidth=1.2)
    b.text(7.45, x.gain.iloc[-1] - down, label, color=GREY, va="center")
ref = R[R.analysis.str.startswith("main") & (R.cut == .3) & (R.measure == "reference gain")].value.item()
b.axhline(ref, color=GREY, lw=1, ls="--")
b.text(1, ref + .85, "reference gain (dashed)", color=GREY)
b.set(xlabel="Number of radiologists per image (majority)", ylabel="Measured gain (points)", xticks=[1, 3, 5, 7], xlim=(.5, 9.8), ylim=(0, 5))
b.set_title("B. More readers, AI cut-off 0.3", loc="left", fontsize=9)
save(fig, "fig_human")

# Networks
T, H = pd.read_csv("results/approval_rates.csv"), pd.read_csv("results/hypotheses.csv")
T = T[T.updates == "good updates"].set_index("labels")[["no influence", "r=0.05", "r=0.1", "r=0.2"]]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=1.0))
for m, color, marker, label, up in (("blind flips, 1 reader", BLUE, "o", "blind, all flips", 0), ("half of the flips", GREEN, "s", "blind, half", 0),
                                    ("influenced, 3 readers", VIOLET, "D", "influenced,\n3 readers", 2.5), ("influenced labels", ORANGE, "^", "influenced,\n1 reader", -1)):
    a.plot([0, 5, 10, 20], T.loc[m], marker + "-", color=color, lw=2, ms=6.5, mec="white")
    a.text(20.8, T.loc[m].iloc[-1] + up, label, color=GREY, va="center")
a.set(xlabel="How often a reader accepts\nan old mistake (%)", ylabel="Good updates approved (%)", xticks=[0, 5, 10, 20], xlim=(-1, 37), ylim=(-5, 80))
a.grid(axis="y", color=LIGHT, lw=.6)
a.set_axisbelow(True)
a.set_title("A. Approval of good updates", loc="left", fontsize=9)
labels = ["All networks (planned)", "$\\geq$5 points better than\nthe commonest class", "No EfficientNet", "No 500-image networks", "All three rules",
          "Same type, other size", "Without skin", "Without blood", "Without tissue", "Without CT organs"]
for i, r in enumerate(H.itertuples()):
    b.plot([r.influenced, r.blind], [i, i], color=LIGHT, lw=3, zorder=1)
    b.plot(r.influenced, i, "^", color=ORANGE, ms=7, mec="white", label="influenced, 1 reader" if i == 0 else None)
    b.plot(r.blind, i, "o", color=BLUE, ms=7, mec="white", label="blind, all flips" if i == 0 else None)
b.set(yticks=range(len(H)), yticklabels=[f"{l} ({n})" for l, n in zip(labels, H.good_updates)], xlim=(0, 100), xlabel="Good updates approved\nat $r=0.1$ (%)")
b.invert_yaxis()
b.tick_params(axis="y", length=0)
b.set_title("B. Without weak networks or a data set", loc="left", fontsize=9, x=-.75)
b.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.1, -.27), handletextpad=.1, columnspacing=1)
save(fig, "fig_exp")
print("wrote results/fig_human and results/fig_exp (pdf, png)")
