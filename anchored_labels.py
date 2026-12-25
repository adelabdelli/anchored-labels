"""Tools for comparing an old and a new classifier when the labels may be influenced by the old one.

Notation, as in the paper: o = answers of the old model, w = answers of the new model, y = true classes, lab = recorded labels.
A flip is an image on which the two models disagree. All arrays have one entry per image.
"""
from functools import lru_cache
import numpy as np
from scipy.stats import binom, norm

Z95 = norm.ppf(.95)


# ---------- theory ----------
def expected_measured_gain(o, w, y, r):
    """Gain (new minus old accuracy) that influenced labels are expected to show. r = chance, per image, that a reader accepts an old mistake."""
    gain = (w == y).mean() - (o == y).mean()
    churn = (o != w).mean()
    helpful, neutral = (o != y) & (w == y), (o != y) & (w != y) & (o != w)
    weight = 2. * helpful + neutral
    r_mean = (np.broadcast_to(r, len(y)) * weight).sum() / max(weight.sum(), 1)
    return gain - r_mean * (churn + gain)


def reversal_point(gain, churn):
    """A better model is expected to look worse when readers accept more than this share of the old mistakes."""
    return gain / (churn + gain)


def images_needed(gain, churn, power=.80):
    """Images needed to approve a better model: one-sided 5% sign test on blind labels, normal approximation, no neutral flips."""
    return int(np.ceil((Z95 * np.sqrt(churn) + norm.ppf(power) * np.sqrt(churn - gain * gain)) ** 2 / gain ** 2))


# ---------- simulated readers ----------
def blind_reader(y, error, classes, rng):
    """The true class, or a random wrong class with probability `error`."""
    return np.where(rng.random(len(y)) < error, (y + rng.integers(1, classes, len(y))) % classes, y)


def influenced_reader(y, o, r, error, classes, rng):
    """A reader who saw the old answer and, when disagreeing with it, adopts it with probability r."""
    own = blind_reader(y, error, classes, rng)
    return np.where((own != o) & (rng.random(len(y)) < r), o, own)


def majority_of_three(a, b, c):
    """The first reader decides when all three differ."""
    return np.where(b == c, b, a)


# ---------- approval tests: True means "approve the new model" ----------
@lru_cache(maxsize=None)
def _wins_needed(n):
    """Smallest number of wins among n that is significant in the one-sided exact 5% sign test."""
    return int(np.argmax(binom.sf(np.arange(n + 2) - 1, n, .5) <= .05))


def sign_test(o, w, lab):
    """One-sided exact sign test at the 5% level on the images where exactly one model agrees with the label."""
    up, down = ((w == lab) & (o != lab)).sum(), ((o == lab) & (w != lab)).sum()
    return up + down > 0 and up >= _wins_needed(int(up + down))


def half_of_the_flips(o, w, lab, blind, rng):
    """Difference estimator: blind labels on a random half of the flips correct the recorded labels on all flips. z-test at 5%.

    Only the blind labels of the selected half are used.
    """
    n, flips = len(o), np.flatnonzero(o != w)
    K = len(flips)
    m = K // 2
    if m < 5:
        return False
    z_lab, z_blind = [(w[flips] == l[flips]).astype(float) - (o[flips] == l[flips]) for l in (lab, blind)]
    chosen = rng.permutation(K)[:m]
    d = (z_blind - z_lab)[chosen]
    gain = (z_lab.sum() + K * d.mean()) / n
    var = K / n ** 2 + K ** 2 * (1 - m / K) * d.var(ddof=1) / m / n ** 2
    return gain / np.sqrt(var) > Z95


def formula_correction(o, w, lab, audit, audit_blind):
    """Inverts the bias formula with r estimated on images read blind. Returns (approve, corrected gain in points).

    NOT RECOMMENDED: when readers make ordinary mistakes it approves many models that are not better. Included because the paper tests it.
    """
    n, z = len(o), (w == lab).astype(float) - (o == lab)
    bad = o[audit] != audit_blind
    m = bad.sum()
    if m < 5:
        return False, np.nan
    r = min(((lab[audit][bad] == o[audit][bad]).sum() + .5) / (m + 1), .9)
    g, flip = z.mean(), (o != w).astype(float)
    c = flip.mean()
    G = (g + r * c) / (1 - r)
    var = np.var(z + r * flip) / n / (1 - r) ** 2 + ((c + g) / (1 - r) ** 2) ** 2 * r * (1 - r) / m      # delta method
    return G / np.sqrt(var + 1e-12) > Z95, 100 * G
