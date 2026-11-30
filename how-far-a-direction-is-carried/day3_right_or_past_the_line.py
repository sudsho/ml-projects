"""Day 3 - Right or past the line.

Day 2 found log tau's IACT is a function of the carried distance, with a
floor near 1.4 at 4 to 5 units: one unit at alpha 0.75 (1.41) and a fifth of
a unit at 0.95 (1.42). An IACT of 1.4 is lower than anything the band has
been read against, but the last project's best share, 0.200 joint on 120
studies, was only 1.5 binomial sd above a correct sampler and so could not
say pass. Here the two lowest cells and unit mass at four units (the old
reference, 0.223 over 1280 studies) run on the same studies, enough of them
to read against the 0.143 the band gives on uniform ranks and the 0.185 that
four independent tests at 5% would. No guess was written before this run,
only day 2's question, whether 1.4 is a pass or the least bad.

10 sets of 40 studies x 500 simulations, the per-chain mass after the 25 +
50 + 100 windows for the two refresh cells and the identity for unit mass,
all three from the same warmed state, 50 burn then 99 kept, 40 gradients a
draw. Acceptance 0.996 to 0.998.

0. Which line. The joint here is any of four parameters, and the rejection
   share project's 0.143 is its joint over three (1 - 0.95^3). Four
   independent tests at 5% give 0.185, and tying mu to theta_1 only lowers
   that, so 0.185 is the top of what a correct sampler reads here and 0.143
   is not a line for this joint at all. Each parameter alone should read
   0.048 to 0.053, sd 0.011 at 400.

1. Both refresh cells read as a correct sampler. One unit at 0.75 fails
   0.190 joint, 0.052 mu, 0.060 log tau, +0.3 sd over 0.185 and log tau
   +0.9 sd over 0.05. A fifth of a unit at 0.95 is 0.195 / 0.037 / 0.072,
   +0.5 sd joint, log tau +2.0 sd. The joint's excess over mu and log tau is
   spread on the other two parameters at about 0.046 each, which is the null.
   So an IACT of 1.4 on log tau is a pass on 400 studies, the first variant
   in four projects whose share is shown to sit on a correct sampler's and
   not only under the old line of 0.25.

2. Unit mass at four units comes back at 0.225 / 0.058 / 0.080 on these
   studies, the old 0.223 over 1280 to within 0.002, +2.1 sd joint and log
   tau +2.7 sd. The lag-1 does not see it again: unit mass has the lowest
   log tau lag-1 of the three (+0.04 against +0.11 and +0.12) and the worst
   log tau share.

3. Paired on the same studies none of the three is told from another. 1u
   a.75 minus 0.2u a.95 is -0.005 joint (paired sd 0.021) and -0.013 on log
   tau (0.013); the refreshes minus unit mass are -0.035 and -0.030 joint
   (0.023), 1.3 to 1.5 sd. The two cells with the same IACT read the same,
   which is day 2's claim from the other side. To separate either refresh
   from unit mass at two paired sd would take about 700 studies.

4. The spread is binomial. The between-set variance over the binomial's is
   1.49 / 0.56 / 1.75 joint and 1.00 / 1.03 / 0.82 on log tau, and with ten
   sets a ratio has to pass about 1.9 before it means anything. Sets run
   0.075 to 0.300 for the same sampler, so one set of 40 still cannot say
   pass.

The price is 8460 gradients a study for the refresh (2500 the warmup)
against 6710 for unit mass, which needs only the fast window. Day 4 runs the
refresh on the centred model, where NUTS failed every study.

NumPy only. Fixed seeds. About 1500 seconds, 150 a set.
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import day1_what_the_lag1_misses as h1  # noqa: E402  (puts the tree project's day 4 on the path as r4)
from day1_what_the_lag1_misses import r4, m1, es, draw_studies, params  # noqa: E402

d1, d2, KEYS = r4.d1, r4.d2, r4.KEYS

# the tree project's day 4 reseeds on import; reseed so these studies are fresh.
es.RNG = np.random.default_rng(271)
d1.RNG = np.random.default_rng(272)
d2.RNG = np.random.default_rng(273)

L, SIZES, STUDIES, BURN, LAG_CHAINS = r4.L, r4.SIZES, r4.STUDIES, r4.BURN, r4.LAG_CHAINS
SETS = 10
# The rejection share project's two lines: the band's joint share on uniform ranks (its day 1, 0.143) and four
# independent tests at 5% (0.185).
NULL, FOUR = 0.143, 0.185
# (label, leapfrog steps a transition, transitions a kept draw, alpha, mass). 40 gradients a kept draw each.
# "unit" is the identity mass from the same warmed start, alpha 0, one transition of four units.
VARIANTS = [("1u a.75", 10, 4, 0.75, "warm"), ("0.2u a.95", 2, 20, 0.95, "warm"), ("unit 4u", 40, 1, 0.0, "unit")]


def sbc_refresh(z, truth, minv, seed):
    """BURN then L kept draws of every variant from the same warmed state; ranks, pilots and acceptance."""
    r, k = z.shape[0], len(VARIANTS)
    masses = [minv if m == "warm" else np.ones_like(minv) for *_, m in VARIANTS]
    zs = [z.copy() for _ in range(k)]
    gens = [np.random.default_rng([seed, i]) for i in range(k)]
    ps = [gens[i].standard_normal(z.shape) / np.sqrt(masses[i]) for i in range(k)]
    below = [np.zeros((r, 4), np.int32) for _ in range(k)]
    kept = [np.empty((L, LAG_CHAINS, 3)) for _ in range(k)]
    acc = np.zeros(k)
    for t in range(BURN + L):
        for i, (_, steps, thin, alpha, _) in enumerate(VARIANTS):
            for _ in range(thin):
                zs[i], ps[i], ok = r4.ghmc(zs[i], ps[i], masses[i], steps, alpha, gens[i])
                if t >= BURN:
                    acc[i] += ok.mean() / (thin * L)
            if t >= BURN:
                p = params("noncentred", zs[i])
                kept[i][t - BURN] = p[:LAG_CHAINS][:, [0, 1, 3]]
                below[i] += p < truth
    return below, kept, acc


def dispersion(per_set, pooled, n):
    """Variance of the per-set shares over the binomial's at the pooled share, n studies a set."""
    b = pooled * (1.0 - pooled) / n
    return np.var(per_set, ddof=1) / b if b > 0 else np.nan


def main():
    t0 = time.time()
    np.seterr(all="ignore")
    nmax = SIZES[-1]
    r = STUDIES * nmax

    s, _ = d2.shape_stats(nmax)
    crits = {k: v for k, v in d2.critical_values(dict(s, n=nmax)).items() if k in KEYS}
    band, crit = s["band"], crits["band"]

    print(f"non-centred eight schools at eps {r4.EPS}, {SETS} sets of {STUDIES} x {nmax}, all variants on the same "
          f"studies from the same warmed state, {BURN} burn then {L} kept, 40 gradients a draw")
    rec = {lab: {"joint": [], "mu": [], "log tau": [], "lag": [], "acc": []} for lab, *_ in VARIANTS}
    for rep in range(SETS):
        truth, y = draw_studies(r)
        es.Y = y
        z, minv, _ = m1.warmup(r)
        below, kept, acc = sbc_refresh(z, truth, minv, 2710 + rep)
        line = f"set {rep + 1:2d}"
        for i, (lab, *_) in enumerate(VARIANTS):
            rr = below[i].reshape(STUDIES, nmax, 4)
            alone = np.stack([band(d1.rank_counts(rr[:, :, q])) > crit for q in range(4)], 1)
            for key, v in (("joint", alone.any(1)), ("mu", alone[:, 0]), ("log tau", alone[:, 1]),
                           ("lag", m1.lag1(kept[i])), ("acc", acc[i])):
                rec[lab][key].append(v)
            line += f"  {lab} {alone.any(1).mean():.3f} / {alone[:, 1].mean():.3f}"
        print(f"{line}   ({time.time() - t0:.0f} s)", flush=True)

    n = SETS * STUDIES
    sd_null, sd_four = np.sqrt(NULL * (1 - NULL) / n), np.sqrt(FOUR * (1 - FOUR) / n)
    print(f"\n1. over the {n} studies (joint / mu / log tau), binomial sd at {NULL} is {sd_null:.3f}, at {FOUR} {sd_four:.3f}")
    pooled = {}
    for lab, *_ in VARIANTS:
        x = {k: np.concatenate(rec[lab][k]) for k in ("joint", "mu", "log tau")}
        pooled[lab] = x
        lag = np.mean(rec[lab]["lag"], 0)
        j = x["joint"].mean()
        print(f"  {lab:10s} {j:.3f} / {x['mu'].mean():.3f} / {x['log tau'].mean():.3f}   "
              f"z vs {NULL} {(j - NULL) / sd_null:+.1f}, vs {FOUR} {(j - FOUR) / sd_four:+.1f}   "
              f"acc {np.mean(rec[lab]['acc']):.3f}  lag-1 mu {lag[0]:+.2f} log tau {lag[1]:+.2f}")

    print(f"\n2. between-set spread over the binomial's, {SETS} sets of {STUDIES}")
    for lab, *_ in VARIANTS:
        for k in ("joint", "log tau"):
            per = np.array([v.mean() for v in rec[lab][k]])
            print(f"  {lab:10s} {k:7s} sets {per.min():.3f} to {per.max():.3f}  ratio {dispersion(per, per.mean(), STUDIES):.2f}")

    print("\n3. paired on the same studies, joint and log tau: share difference and its paired sd")
    labs = [lab for lab, *_ in VARIANTS]
    for a in range(len(labs)):
        for b in range(a + 1, len(labs)):
            for k in ("joint", "log tau"):
                dlt = pooled[labs[a]][k].astype(float) - pooled[labs[b]][k].astype(float)
                print(f"  {labs[a]} - {labs[b]} {k:7s} {dlt.mean():+.3f} (sd {dlt.std(ddof=1) / np.sqrt(n):.3f}), "
                      f"discordant {np.mean(dlt != 0):.3f}")
    print(f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
