"""Independent solver and bidder-level simulations for the fixed-book bounds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from bounds import marginal_award_interval, nearest_lot_floor, shortfall_bounds
from study import AWARDS, TENDERS, BASE, STRESSES

TOL = 1e-8


def lp_error(award, tender, p, left, right, stress, expected):
    """Optimize gross at-stop bids, with constraints stated in the original units."""
    identity = np.eye(3)
    a = np.vstack([p * identity, (1 - p) * identity, np.full(3, p), np.full(3, -p)])
    b = np.r_[award, tender - award, right, -left]
    reserve = (1 - p) * np.array([1 - stress, 1, 1])
    endpoints = []
    for sign in (-1, 1):
        solution = linprog(sign * reserve, A_ub=a, b_ub=b, method='highs',
                           options={'primal_feasibility_tolerance': 1e-9})
        if not solution.success:
            raise RuntimeError(solution.message)
        endpoints.append(max(0, stress * award[0] - reserve @ solution.x))
    return max(abs(np.asarray(endpoints) - expected))


def simulation_chunk(task):
    seed, books = task
    rng = np.random.default_rng(seed)
    counts = dict(continuous_books=0, continuous_failures=0, continuous_lp_problems=0,
                  continuous_width_sum=0.0, rounded_capped_books=0,
                  rounded_exact_rate_failures=0, rounded_relaxed_rate_failures=0,
                  rounded_nearest_lot_failures=0,
                  rounded_cap_hits=0, rounded_books_with_material_gap=0,
                  rounded_relaxed_material_certificates=0)
    max_lp_error = 0.0
    for _ in range(books // 5000):
        n = 5000
        p = rng.uniform(.002, 1., n)
        p[::25] = 1.0
        below = rng.gamma(.8, 1, (n, 3)) * np.exp(rng.uniform(-2, 2, (n, 1)))
        at = rng.gamma(.75, 1.7, (n, 3))
        above = rng.gamma(1.3, 2.5, (n, 3))
        awards, tenders, lo, hi, stop_share, reserves = disclose(below, at, above, p)

        for stress in np.array(STRESSES) / 100:
            lower, upper = shortfall_bounds(awards, tenders, p, lo, hi, stress)
            weighted = (1 - stress) * reserves[:, 0] + reserves[:, 1:].sum(axis=1)
            actual = np.maximum(0, stress * awards[:, 0] - weighted)
            counts['continuous_failures'] += int(((actual < lower - TOL) | (actual > upper + TOL)).sum())
            counts['continuous_width_sum'] += float(np.sum(upper - lower))
            for i in range(5):
                error = lp_error(awards[i], tenders[i], p[i], lo[i], hi[i], stress, (lower[i], upper[i]))
                max_lp_error = max(max_lp_error, error)
                counts['continuous_lp_problems'] += 2
        counts['continuous_books'] += n

        # 12 bidders per class with a unit grid. Caps apply after their below-stop awards.
        # The deliberately small bids make rounding economically visible in this check.
        p = np.rint(p * 10000) / 10000
        units = rng.choice([1, 10, 100, 1000], n)[:, None, None]
        below_micro = rng.poisson(1.5, (n, 3, 12)) * units
        at_micro = rng.poisson(3.0, (n, 3, 12)) * units
        above_micro = rng.poisson(4.0, (n, 3, 12)) * units
        cap = rng.integers(0, 5, size=(n, 3, 12)) * units
        cap = np.where(rng.random((n, 3, 12)) < .2, cap, at_micro)
        at_award = np.minimum(at_micro, np.maximum(1, np.floor(at_micro * p[:, None, None] + .5)))
        at_award = np.minimum(at_award, cap)
        caps_bind = cap < at_micro
        accepted = (below_micro + at_award).sum(axis=2)
        bid = (below_micro + at_micro + above_micro).sum(axis=2)
        par = accepted.sum(axis=1)
        stop_share = at_award.sum(axis=(1, 2)) / par
        low, med, stop = quantiles(stop_share)
        _, hi = marginal_award_interval(low, med, stop)
        accepted = accepted / par[:, None]
        bid = bid / par[:, None]
        available = np.minimum(at_micro - at_award, np.maximum(0, cap - at_award))
        actual = np.maximum(0, accepted[:, 0] - available[:, 1:, :].sum(axis=(1, 2)) / par)
        ideal, _ = shortfall_bounds(accepted, bid, p, np.zeros(n), hi)
        relaxed, _ = shortfall_bounds(accepted, bid, 2 * p / 3, np.zeros(n), hi)
        lot_adjusted, _ = shortfall_bounds(accepted, bid, nearest_lot_floor(p), np.zeros(n), hi)
        counts['rounded_capped_books'] += n
        counts['rounded_cap_hits'] += int(caps_bind.any(axis=(1, 2)).sum())
        counts['rounded_exact_rate_failures'] += int((ideal > actual + TOL).sum())
        counts['rounded_relaxed_rate_failures'] += int((relaxed > actual + TOL).sum())
        counts['rounded_nearest_lot_failures'] += int((lot_adjusted > actual + TOL).sum())
        counts['rounded_books_with_material_gap'] += int((actual >= .05).sum())
        counts['rounded_relaxed_material_certificates'] += int((relaxed >= .05).sum())

    return counts, max_lp_error


def quantiles(stop_share):
    # All inframarginal awards can sit at a single lower yield for these books.
    stop = np.ones_like(stop_share)
    return (np.where(stop_share <= .95, 0, 1), np.where(stop_share <= .5, 0, 1), stop)


def disclose(below, at, above, p):
    awards = below + p[:, None] * at
    tenders = below + at + above
    par = awards.sum(axis=1)
    share = (p[:, None] * at).sum(axis=1) / par
    lo, hi = marginal_award_interval(*quantiles(share))
    return awards / par[:, None], tenders / par[:, None], lo, hi, share, (
        (1 - p[:, None]) * at / par[:, None])


def check_real_chunk(records):
    largest = 0.0
    problems = 0
    for award, tender, p, lo, hi, intervals in records:
        for stress, expected in zip(STRESSES, intervals):
            largest = max(largest, lp_error(award, tender, p, lo, hi, stress / 100, expected))
            problems += 2
    return problems, largest


def identical_disclosures():
    # Both books have common tender/award vectors and accepted-yield quantiles.
    # The first columns are at the 5th percentile, median, stop and above the stop.
    # Each row represents a bidder class in the same order as in the main panel.
    books = [
        np.array([[5, 10, 30, 25], [0, 30, 0, 25], [0, 40, 0, 20]]),
        np.array([[5, 25, 0, 40], [0, 5, 50, 0], [0, 35, 10, 15]]),
    ]
    p = .5
    allocations = np.array([1, 1, p, 0])
    disclosures = []
    gaps = []
    for book in books:
        accepted_steps = book * allocations
        accepted = accepted_steps.sum(axis=1)
        tendered = book.sum(axis=1)
        cumulative = np.cumsum(accepted_steps.sum(axis=0))
        quantile_positions = np.searchsorted(cumulative, [5, 50])
        disclosures.append(np.r_[accepted, tendered, quantile_positions])
        gaps.append(max(0., 1 - book[1:, :3].sum() / 100))
    if not np.array_equal(*disclosures) or not np.allclose(gaps, [.3, 0.]):
        raise AssertionError('The two counterexample books must have the same disclosure')
    return {'books': [b.tolist() for b in books], 'proration': p, 'shortfalls': gaps}


def run(root, workers):
    panel = pd.concat([pd.read_csv(root / scope / 'auction_bounds.csv')
                       for scope in ('historical', 'validation')], ignore_index=True)
    nominal = panel.loc[panel['product'].eq('nominal')]
    records = []
    for row in nominal.to_dict('records'):
        q = row['comp_accepted']
        records.append((np.array([row[key] for key in AWARDS]) / q,
                        np.array([row[key] for key in TENDERS]) / q, row['allocation_pctage'] / 100,
                        row['quantile_stop_floor'], row['quantile_stop_ceiling'],
                        [(row[f'lower_{k}'], row[f'upper_{k}']) for k in STRESSES]))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        simulations = list(pool.map(simulation_chunk, [(23871 + 71 * k, 50000) for k in range(12)]))
        lp = list(pool.map(check_real_chunk, [records[k::12] for k in range(12)]))

    counts = {key: sum(batch[key] for batch, _ in simulations) for key in simulations[0][0]}
    counts['continuous_mean_interval_width'] = counts.pop('continuous_width_sum') / (
        counts['continuous_books'] * len(STRESSES))
    counts['continuous_max_lp_error'] = max(error for _, error in simulations)
    counts['empirical_auctions_checked'] = len(records)
    counts['empirical_lp_problems'] = sum(problems for problems, _ in lp)
    counts['empirical_max_lp_error'] = max(error for _, error in lp)
    counts['cpu_workers'] = workers
    counts['identical_disclosures'] = identical_disclosures()
    if (counts['continuous_failures'] or counts['rounded_relaxed_rate_failures']
            or counts['rounded_nearest_lot_failures']
            or counts['continuous_max_lp_error'] > TOL or counts['empirical_max_lp_error'] > TOL):
        raise AssertionError(counts)
    rendered = json.dumps(counts, indent=2)
    (root / 'verification.json').write_text(rendered + '\n', encoding='utf-8')
    print(rendered)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=BASE / 'results')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    args = parser.parse_args()
    run(args.results, args.workers)
