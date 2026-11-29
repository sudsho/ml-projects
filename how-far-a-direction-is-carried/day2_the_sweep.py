"""Day 2 - The sweep.

The project started from the claim that the carried distance, length / (1 -
alpha), does not decide a refresh: two units at 0.8 and half a unit at 0.95
carry a direction ten units and read 0.125 and 0.075 on log tau. Day 1 says
the band reads log tau's IACT, so the sweep is read in IACT and not in 120
studies a cell. Guess written before this run: the claim holds, and the best
alpha sits at a different carried distance for each length.

1000 long chains, each on its own study, the same per-chain mass after the
25 + 50 + 100 windows, 50 burn and 600 kept, every cell at 40 gradients a
draw. Lengths 0.2, 0.5 and 1 unit (2, 5 and 10 steps at eps 0.1; a true
quarter unit is 2.5 steps and does not divide 40), alpha 0 to 0.98, 21
cells. Acceptance is 0.996 to 0.998 everywhere, so nothing below is the
Metropolis test.

1. Day 1's four shared cells come back within 0.07 (1u a0 3.34 against 3.27,
   a.8 1.44 against 1.42, a.95 2.55 against 2.49, half u a.95 1.84 both), so
   the readings are not the draw.

2. The guess is wrong, and so is the claim it rested on. Past two units of
   carry, log tau's IACT is a function of the carried distance to within
   0.15 whatever the length: at 2 units 1.51 / 1.57 / 1.65, at 4-5 units
   1.41 to 1.47 for all four cells, at 10 units 1.87 / 1.84 / 1.82. The
   curve is a U, 14.0 at 0.2 units carried, about 1.4 at 4 to 5, then up
   again to 2.99 at 25 and 4.40 at 50, so the Spearman over all 21 cells
   (-0.34) says nothing. Only at a carry of 1 unit does the length matter
   (0.2u 2.25, half u 2.51, 1u 3.34), shorter and kept being better than
   longer and fresh.

3. Every length has its best alpha at a carry of 4 to 5 units: 0.2u at 0.95
   (1.42), half u at 0.9 (1.47), 1u at 0.75 (1.41, the lowest anywhere).
   That is near the quarter period of mu the trajectory length project
   found, 3.8 units. So the "two units at 0.8 against half a unit at 0.95"
   puzzle is not the carry: two units at 0.8 is carry 10, the same as half
   a unit at 0.95, and both sit on the far side of the U at 1.8. Day 4's
   0.125 against 0.075 between them is 0.05 apart at 120 studies, under two
   binomial sd, the same swap day 1 already called noise.

4. mu does not limit anything: its batch-means IACT is under 1 from a carry
   of 2 units on and down to 0.13 at 50 (lag-1 -0.62), antithetic the whole
   way. Log tau is the coordinate, and it is only ever positively
   correlated, so Geyer's sum is trusted here (it agrees with batch means to
   within 0.6 on every cell but 0.2u a0, which is 14.0 against 12.0).

So the one number about a variant is the carried distance, with a floor near
IACT 1.4 at 4 to 5 units. Day 3 runs 1u a.75 and 0.2u a.95 (the two lowest)
and unit mass at four units on 400 or more studies, to see whether an IACT
of 1.4 is a pass or only the least bad.

NumPy only. Fixed seeds. About 220 seconds.
"""

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import day1_what_the_lag1_misses as d1  # noqa: E402  (autocorr, iact_geyer, batch_iact; puts the older projects on the path)
from day1_what_the_lag1_misses import r4, m1, es, draw_studies, params  # noqa: E402

es.RNG = np.random.default_rng(261)

CHAINS = 1000
BURN = 50
N = 600
GRADS = 40
# Lengths in leapfrog steps at day 4's eps 0.1, so 2 steps is 0.2 units. A true quarter
# unit is 2.5 steps and 40 gradients a draw has to divide by the length, so 0.2 it is.
LENGTHS = {"0.2u": 2, "half u": 5, "1u": 10}
ALPHAS = [0.0, 0.5, 0.75, 0.8, 0.9, 0.95, 0.98]
# Day 1's log tau IACT against day 4's band share on log tau, for the four refresh cells it shares with
# this grid, to read a share off an IACT without running 120 studies a cell.
DAY1 = {("1u", 0.0): (3.27, 0.267), ("1u", 0.8): (1.42, 0.075), ("1u", 0.95): (2.49, 0.175),
        ("half u", 0.95): (1.84, 0.075)}


def carried(length, alpha):
    """How far one direction is carried before the refresh has replaced most of it, in units: length / (1 - alpha)."""
    return LENGTHS[length] * r4.EPS / (1.0 - alpha)


def sweep(z, minv, seed):
    """burn then N kept draws of every (length, alpha) cell from the same warmed state, GRADS gradients a draw.

    Returns the kept (mu, log tau) per cell and each cell's acceptance rate.
    """
    cells = [(lab, a) for lab in LENGTHS for a in ALPHAS]
    zs = [z.copy() for _ in cells]
    gens = [np.random.default_rng([seed, i]) for i in range(len(cells))]
    ps = [gens[i].standard_normal(z.shape) / np.sqrt(minv) for i in range(len(cells))]
    kept = [[] for _ in cells]
    acc = np.zeros(len(cells))
    for t in range(BURN + N):
        for i, (lab, a) in enumerate(cells):
            steps = LENGTHS[lab]
            for _ in range(GRADS // steps):
                zs[i], ps[i], ok = r4.ghmc(zs[i], ps[i], minv, steps, a, gens[i])
                acc[i] += ok.mean()
            if t >= BURN:
                kept[i].append(params("noncentred", zs[i])[:, [0, 1]])
    turns = (BURN + N) * np.array([GRADS // LENGTHS[lab] for lab, _ in cells])
    return cells, [np.stack(x) for x in kept], acc / turns


def main():
    t0 = time.time()
    np.seterr(all="ignore")

    print(f"1. non-centred eight schools at eps {r4.EPS}, per-chain mass after the 25 + 50 + 100 windows, "
          f"{CHAINS} chains each on its own study, {GRADS} gradients a draw, {N} kept")
    _, y = draw_studies(CHAINS)
    es.Y = y
    z, minv, _ = m1.warmup(CHAINS)
    cells, kept, acc = sweep(z, minv, 2610)
    print(f"  ({time.time() - t0:.0f} s)", flush=True)

    res = {}
    for (lab, a), x, ac in zip(cells, kept, acc):
        rho = d1.autocorr(x, 300)
        tau, stop = d1.iact_geyer(rho)
        bm = d1.batch_iact(x, d1.BATCH)
        res[(lab, a)] = (tau, bm, rho[1])
        print(f"  {lab:6s} a {a:.2f} carried {carried(lab, a):5.1f}u acc {ac:.3f}  "
              f"mu lag-1 {rho[1, 0]:+.2f} bm {bm[0]:5.2f}   log tau lag-1 {rho[1, 1]:+.2f} "
              f"IACT {tau[1]:5.2f} (to lag {stop[1]:3d}) bm {bm[1]:5.2f}", flush=True)

    print("\n2. against day 1 on the cells it shares (log tau IACT, then day 1's)")
    for key, (tau1, share) in DAY1.items():
        print(f"  {key[0]:6s} a {key[1]:.2f}  IACT {res[key][0][1]:5.2f}  day 1 {tau1:5.2f}  day 4 share {share:.3f}")

    print("\n3. is log tau's IACT a function of the carried distance: cells grouped by it")
    groups = {}
    for key in cells:
        groups.setdefault(round(carried(*key), 2), []).append(key)
    for d, keys in sorted(groups.items()):
        if len(keys) > 1:
            row = "  ".join(f"{lab} a{a:.2f} {res[(lab, a)][0][1]:5.2f}" for lab, a in keys)
            print(f"  carried {d:5.2f}u   {row}")
    dist = np.array([carried(*k) for k in cells])
    tau = np.array([res[k][0][1] for k in cells])
    print(f"  Spearman IACT vs carried over all {len(cells)} cells {d1.spearman(tau, dist):+.2f}")
    for lab in LENGTHS:
        row = [res[(lab, a)][0][1] for a in ALPHAS]
        best = ALPHAS[int(np.argmin(row))]
        print(f"  {lab:6s} best alpha {best:.2f}  IACT {min(row):5.2f}  carried {carried(lab, best):5.1f}u")
    k = min(cells, key=lambda c: res[c][0][1])
    print(f"  lowest log tau IACT anywhere: {k[0]} a {k[1]:.2f}, {res[k][0][1]:.2f}")
    print(f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
