"""Reproducible robustness, withdrawal curves, and matched auction comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import os
from pathlib import Path
import sys

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from bounds import nearest_lot_floor, shortfall_bounds
from study import AWARDS, TENDERS, bootstrap_chunk

TOL = 1e-10
MATERIAL = .05
WINDOWS = ('2009–2025', 'Jan–Nov 2026')
SCAN = np.arange(101) / 100


def at_least(value, threshold):
    return value >= threshold - TOL


def summary(bounds):
    return len(bounds), int(at_least(bounds, MATERIAL).sum()), bounds.mean()


def cutoff_grid(panel, window):
    for cover, nondealer in itertools.product((2, 2.25, 2.5, 2.75, 3), (1, 1.05, 1.10, 1.15)):
        eligible = panel.loc[at_least(panel.bid_to_cover_ratio, cover)
                             & at_least(panel.other_tender_cover, nondealer)]
        for material in (.025, .05, .10, .15):
            hits = at_least(eligible.rounded_lower_100, material)
            yield {'window': window, 'bid_to_cover': cover, 'nondealer_cover': nondealer,
                   'material': material, 'n': len(hits), 'hits': hits.sum(), 'rate': hits.mean()}


def withdrawal_profile(sample, window):
    par = sample.comp_accepted.to_numpy()[:, None]
    awards, tenders = sample[AWARDS].to_numpy() / par, sample[TENDERS].to_numpy() / par
    proration = sample.allocation_pctage.to_numpy() / 100
    stop_cap = sample.quantile_stop_ceiling.to_numpy()
    metrics, minima = [], []
    for variant, rate in [('exact', proration), ('nearest_lot', nearest_lot_floor(proration))]:
        odds = (1 - rate) / rate
        caps = np.minimum(odds[:, None] * awards, tenders - awards)
        reserve = np.minimum(odds * stop_cap, caps.sum(axis=1))
        reserve_other = np.minimum(reserve, caps[:, 1:].sum(axis=1))
        slope = awards[:, 0] + reserve - reserve_other
        critical = np.divide(MATERIAL + reserve, slope, out=np.full_like(slope, np.inf), where=slope > 0)
        raw = np.maximum(0, SCAN[:, None] * slope - reserve)
        for i in (25, 50, 75, 100):
            saved = f'{"rounded_" if variant == "nearest_lot" else ""}lower_{i}'
            if not np.allclose(raw[i], sample[saved], atol=TOL, rtol=0):
                raise AssertionError(f'Withdrawal inversion disagrees with {saved}')
        hits = at_least(raw, MATERIAL)
        attainable = at_least(1.0, critical)
        if not np.array_equal(attainable, hits[-1]):
            raise AssertionError('The inversion and withdrawal profile give different attainability')
        weight = sample.comp_accepted.to_numpy()
        for w, row, certified in zip(SCAN, raw, hits):
            metrics.append({'window': window, 'variant': variant, 'withdrawal': w, 'n': len(sample),
                            'hits': certified.sum(), 'rate': certified.mean(), 'mean_lower': row.mean(),
                            'par_weighted_lower': np.average(row, weights=weight),
                            'par_weighted_rate': np.average(certified, weights=weight)})
        finite = critical[attainable]
        minima.append({'window': window, 'variant': variant, 'n': len(sample),
                       'attainable': len(finite), 'unattainable': int((~attainable).sum()),
                       'p25_if_attainable': np.quantile(finite, .25) if len(finite) else np.nan,
                       'median_if_attainable': np.median(finite) if len(finite) else np.nan,
                       'p75_if_attainable': np.quantile(finite, .75) if len(finite) else np.nan})
    return metrics, minima


def information_values(sample, window):
    par = sample.comp_accepted.to_numpy()
    awards, tenders = sample[AWARDS].to_numpy() / par[:, None], sample[TENDERS].to_numpy() / par[:, None]
    proration = sample.allocation_pctage.to_numpy() / 100
    lower, _ = shortfall_bounds(awards, tenders, proration, np.zeros(len(sample)), np.ones(len(sample)))
    variants = {
        'all_rate': sample.raw_bound,
        'exact_proration': lower,
        'exact_quantiles': sample.lower_100,
        'lot_proration': sample.rounded_proration_lower,
        'lot_quantiles': sample.rounded_lower_100,
    }
    for rough, tight in (('all_rate', 'lot_proration'), ('lot_proration', 'lot_quantiles'),
                         ('all_rate', 'exact_proration'), ('exact_proration', 'exact_quantiles'),
                         ('lot_quantiles', 'exact_quantiles')):
        if (variants[tight] + TOL < variants[rough]).any():
            raise AssertionError(f'Lower-bound dominance failed for {rough} and {tight}')
    for name, value in variants.items():
        hits = at_least(value, MATERIAL)
        yield {'window': window, 'specification': name, 'n': len(value), 'hits': hits.sum(),
               'rate': hits.mean(), 'mean_lower': value.mean(),
               'par_weighted_rate': np.average(hits, weights=par),
               'par_weighted_lower': np.average(value, weights=par)}


def leave_one_out(sample, window, period):
    for dropped in sorted(sample[period].unique()):
        bounds = sample.loc[sample[period].ne(dropped), 'rounded_lower_100']
        n, hits, mean = summary(bounds)
        yield {'window': window, 'dropped': dropped, 'n': n, 'hits': hits,
               'rate': hits / n, 'mean_lower': mean}


def block_sensitivity(sample, calendar, window, lengths, pool):
    sample = sample.assign(hit=at_least(sample.rounded_lower_100, MATERIAL).astype(int), n=1)
    monthly = sample.groupby('month')[['hit', 'rounded_lower_100', 'n']].sum().reindex(calendar, fill_value=0)
    for length in lengths:
        jobs = [pool.submit(bootstrap_chunk, monthly.to_numpy(), length, 418267 + i, 4000) for i in range(12)]
        draw = np.concatenate([job.result()[:, 0] for job in jobs])
        low, high = np.quantile(draw[np.isfinite(draw)], [.025, .975])
        yield {'window': window, 'block_months': length, 'draws': len(draw),
               'finite': np.isfinite(draw).sum(), 'low': low, 'high': high}


def tenor_adjusted_rates(prior, recent):
    def by_tenor(sample):
        sample = sample.assign(hit=at_least(sample.rounded_lower_100, MATERIAL))
        return sample.groupby('tenor').hit.agg(n='size', hits='sum', rate='mean')

    detail = by_tenor(prior).add_suffix('_prior').join(by_tenor(recent).add_suffix('_recent'), how='outer')
    detail['common_support'] = detail.n_prior.ge(5) & detail.n_recent.ge(5)
    eligible = detail.loc[detail.common_support]
    weight_prior = eligible.n_prior / eligible.n_prior.sum()
    weight_recent = eligible.n_recent / eligible.n_recent.sum()
    detail['common_weight'] = .5 * (weight_prior + weight_recent)
    records = []
    for period, group, suffix in [('2023–2025', prior, 'prior'), (WINDOWS[1], recent, 'recent')]:
        n, hits, _ = summary(group.rounded_lower_100)
        total = eligible[f'n_{suffix}'].sum()
        rate = eligible[f'hits_{suffix}'].sum() / total
        standardized = np.average(eligible[f'rate_{suffix}'], weights=detail.loc[eligible.index, 'common_weight'])
        records.append({'window': period, 'n': n, 'hits': hits, 'rate': hits / n,
                        'common_n': total, 'common_rate': rate, 'standardized_rate': standardized})
    return detail.reset_index(), pd.DataFrame(records)


def comparable_pairs(sample, window):
    all_pairs = []
    fields = ['bid_to_cover_ratio', 'dealer_share', 'other_tender_cover']
    tolerance = np.array([.10, .02, .05])
    for _, group in sample.groupby(['year', 'tenor'], sort=True):
        covariates = group[fields].to_numpy()
        gap = np.abs(covariates[:, None, :] - covariates[None, :, :])
        close = np.all(gap <= tolerance + TOL, axis=2)
        left, right = np.where(np.triu(close, k=1))
        keys = group.index.to_numpy()
        all_pairs.extend(zip(keys[left], keys[right]))
    keys = np.asarray(all_pairs, dtype=int).reshape(-1, 2)
    two = sample.rounded_lower_100.loc[keys.ravel()].to_numpy().reshape(-1, 2)
    discordance = at_least(two, MATERIAL).sum(axis=1) == 1
    examples = []
    if discordance.any():
        discordant_pairs = keys[discordance]
        best = np.abs(np.diff(two[discordance], axis=1)).ravel().argmax()
        rows = sample.loc[discordant_pairs[best]].sort_values('rounded_lower_100', ascending=False)
        examples = rows[['auction_date', 'cusip', 'tenor', *fields, 'allocation_pctage',
                         'rounded_lower_100']].assign(window=window).to_dict('records')
    result = {'window': window, 'eligible_pairs': len(keys), 'distinct_auctions': len(np.unique(keys)),
              'discordant_pairs': int(discordance.sum()),
              'discordant_auctions': len(np.unique(keys[discordance]))}
    return result, examples


def run(workers):
    out = HERE / 'results'
    panel = pd.read_csv(out / 'bill_auction_estimates.csv')
    panel = panel.assign(month=panel.auction_date.str[:7], year=panel.auction_date.str[:4])
    cohorts = (panel.month.between('2009-01', '2025-12'), panel.month.between('2026-01', '2026-11'))
    results = {name: [] for name in ('thresholds', 'withdrawal_curve', 'withdrawal_minimum',
                                     'information', 'leave_one_out', 'block_sensitivity',
                                     'comparable_pairs', 'pair_examples')}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for window, mask, period, lengths in zip(WINDOWS, cohorts, ('year', 'month'), ((6, 12, 18), (2, 3, 4))):
            cohort = panel.loc[mask]
            sample = cohort.loc[cohort.book_passes]
            results['thresholds'].extend(cutoff_grid(cohort, window))
            curve, minima = withdrawal_profile(sample, window)
            results['withdrawal_curve'].extend(curve)
            results['withdrawal_minimum'].extend(minima)
            results['information'].extend(information_values(sample, window))
            results['leave_one_out'].extend(leave_one_out(sample, window, period))
            calendar = pd.period_range(cohort.month.min(), cohort.month.max(), freq='M').astype(str)
            results['block_sensitivity'].extend(block_sensitivity(sample, calendar, window, lengths, pool))
            pairs, examples = comparable_pairs(sample, window)
            results['comparable_pairs'].append(pairs)
            results['pair_examples'].extend(examples)
    for name, records in results.items():
        pd.DataFrame(records).to_csv(out / f'robustness_{name}.csv', index=False)
    prior = panel.loc[panel.book_passes & panel.month.between('2023-01', '2025-12')]
    recent = panel.loc[panel.book_passes & cohorts[1]]
    detail, standardized = tenor_adjusted_rates(prior, recent)
    detail.to_csv(out / 'robustness_tenor_detail.csv', index=False)
    standardized.to_csv(out / 'robustness_tenor_standardization.csv', index=False)
    print(f'Completed {len(results)} robustness tables and two tenor standardization tables using {workers} workers.')
    print(pd.DataFrame(results['withdrawal_minimum']).to_string(index=False))
    print(pd.DataFrame(results['comparable_pairs']).to_string(index=False))
    print(standardized.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    run(args.workers)
