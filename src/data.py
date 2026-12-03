"""Synthetic heterogeneous student data (tabular + LMS activity sequence).

Every student has latent ability a and engagement e (standard normal).
Tabular features (6): admission score, school certificate mean, age,
study form (0 full-time / 1 part-time), course year (1..4), credits.
Activity: 8 weeks x 7 days x 8 three-hour bins = 448 steps, 3 channels
(resource views, assignment submissions, forum posts), Poisson counts with
  * a daily rhythm (activity peaks in the evening bins),
  * weekly deadlines (day 6 of each week) that raise submissions,
  * "crammers" (30 %) whose activity is concentrated before deadlines,
  * "fading" students (35 %) whose activity decays from a random week 2..6.
The final score depends on ability, base engagement, late-period engagement
(weeks 6-8) and regularity, plus Gaussian noise; low performance means a
score below the 30th percentile.  Long-range information (the fade point and
the late-period level relative to the early level) is therefore needed.
"""
import numpy as np

WEEKS, DAYS, BINS = 8, 7, 8
L = WEEKS * DAYS * BINS  # 448


def generate(n=3000, seed=0, weeks=WEEKS):
    rng = np.random.default_rng(seed)
    T = weeks * DAYS * BINS
    a = rng.standard_normal(n)
    e = rng.standard_normal(n)

    adm = 60 + 12 * (0.7 * a + 0.3 * rng.standard_normal(n))
    cert = 4.0 + 0.4 * (0.6 * a + 0.4 * rng.standard_normal(n))
    age = rng.integers(17, 26, n).astype(float)
    form = (rng.random(n) < 0.2).astype(float)
    year = rng.integers(1, 5, n).astype(float)
    credits = rng.integers(24, 37, n).astype(float)
    tab = np.stack([adm, cert, age, form, year, credits], 1)

    day_rhythm = np.array([0.1, 0.05, 0.3, 0.9, 1.0, 1.2, 1.6, 0.8])
    t = np.arange(T)
    bin_ = t % BINS
    day = (t // BINS) % DAYS
    week = t // (BINS * DAYS)

    crammer = rng.random(n) < 0.30
    fading = rng.random(n) < 0.35
    fade_week = rng.uniform(2, 6, n)
    base = np.exp(0.5 * e - 0.6 * form)                            # (n,)

    fade = np.ones((n, T))
    wk_cont = t / (BINS * DAYS)
    fade[fading] = np.exp(-np.clip(wk_cont[None] - fade_week[fading, None], 0, None) * 0.8)
    deadline = np.where(day == 5, 1.0, 0.0)
    cram_factor = np.where(crammer[:, None], 0.35 + 2.5 * deadline[None], 1.0)

    lam_view = 0.6 * base[:, None] * day_rhythm[bin_][None] * fade * cram_factor
    lam_sub = 0.05 * base[:, None] * (0.3 + 3 * deadline)[None] * day_rhythm[bin_][None] * fade
    lam_forum = 0.08 * base[:, None] * day_rhythm[bin_][None] * fade
    seq = np.stack([rng.poisson(lam_view), rng.poisson(lam_sub), rng.poisson(lam_forum)], -1).astype(np.float32)

    late = fade[:, week >= weeks - 3].mean(1)                        # late-period engagement
    score = (60 + 7 * a + 4 * e + 14 * (late - 0.6) - 3 * crammer
             + rng.normal(0, 5, n))
    y = (score < np.quantile(score, 0.30)).astype(np.float32)
    return tab.astype(np.float32), seq, y


def weekly_aggregates(seq, weeks=WEEKS):
    """Per-week sums of each channel (baseline features)."""
    n = seq.shape[0]
    return seq.reshape(n, weeks, DAYS * BINS, seq.shape[-1]).sum(2).reshape(n, -1)
