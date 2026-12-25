"""Section 6: images and blind readings needed to approve a better model with 80% power, and the power of the exact test in simulation."""
import numpy as np, pandas as pd
from scipy.stats import binom
from anchored_labels import images_needed, reversal_point

rng, rows = np.random.default_rng(0), []
for churn in (.10, .20):
    for gain in (.005, .01, .02, .03):
        n = images_needed(gain, churn)
        flips = rng.binomial(n, churn, 200_000)
        up = rng.binomial(flips, (churn + gain) / 2 / churn)
        power = (binom.sf(up - 1, flips, .5) <= .05).mean()
        rows.append([100 * churn, 100 * gain, n, n * churn, 100 * power, 100 * reversal_point(gain, churn)])
T = pd.DataFrame(rows, columns=["churn", "gain", "images", "blind_readings", "exact_test_power", "reversal_point"])
T.to_csv("results/sample_size.csv", index=False)
print(T.round(1).to_string(index=False))
