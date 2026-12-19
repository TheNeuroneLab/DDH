"""Extended Treasury bill analysis and reproduced final manuscript estimates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from bounds import lot_rounding_floor, nearest_lot_floor, shortfall_bounds
from study import AWARDS, TENDERS, KEY, STRESSES, bootstrap_chunk, load_panel, measure, select_panel
from validate import check_real_chunk

MATERIAL = .05
TOL = 1e-10
BASE_FIELDS = AWARDS + TENDERS + ['comp_tendered', 'comp_accepted']
FREQUENT_BILLS = ('4-Week', '13-Week', '26-Week')


def early_panel():
    frame, audit = load_panel(HERE / 'early_auctions_raw.json', '2008-12-31')
    addenda = pd.read_csv(HERE / 'early_bidder_tables.csv', dtype={'cusip': str})
    in_api = addenda.merge(frame[KEY], on=KEY, how='left', indicator=True)
    in_api.loc[in_api._merge.ne('both')].to_csv(HERE / 'results' / 'unmatched_addenda.csv', index=False)
    frame = frame.merge(addenda[KEY + BASE_FIELDS + ['url']], on=KEY, how='left', validate='one_to_one',
                        suffixes=('', '_archive'))
    conflicts = {}
    for field in BASE_FIELDS:
        legacy = frame[field]
        archival = frame[field + '_archive']
        conflicts[field] = int((legacy.notna() & archival.notna() & legacy.ne(archival)).sum())
        frame[field] = legacy.fillna(archival)
    if any(conflicts.values()):
        raise ValueError(f'Competitive par differs in the overlap: {conflicts}')
    frame.loc[frame.url.notna(), 'source'] = 'Treasury addendum and Fiscal Data legacy'
    early, counts, exclusions = select_panel(frame, 'bills')
    exclusions.to_csv(HERE / 'results' / 'early_exclusions.csv', index=False)
    audit.update(counts)
    audit['matched_addenda'] = int(frame.url.notna().sum())
    audit['unmatched_addenda'] = int(in_api._merge.ne('both').sum())
    audit['parse_issue_count'] = len(json.loads((HERE / 'parse_issues.json').read_text()))
    audit['download_issue_count'] = len(json.loads((HERE / 'download_issues.json').read_text()))
    return measure(early).assign(product='bills'), audit


def december_panel():
    frame, audit = load_panel(HERE.parent / 'auctions_raw.json', '2026-12-16', HERE / 'december_2026_raw.json')
    december = frame.loc[frame.auction_date.ge('2026-12-01')]
    panels = []
    for product in ('bills', 'nominal', 'tips'):
        sample, counts, exclusions = select_panel(december, product)
        audit[product] = counts
        panels.append(measure(sample).assign(product=product))
        exclusions.to_csv(HERE / 'results' / f'december_{product}_exclusions.csv', index=False)
    return pd.concat(panels, ignore_index=True), audit


def extend_rounding(panel):
    par = panel.comp_accepted.to_numpy()[:, None]
    awards = panel[AWARDS].to_numpy() / par
    tenders = panel[TENDERS].to_numpy() / par
    rate = nearest_lot_floor(panel.allocation_pctage.to_numpy() / 100)
    bounds = panel.quantile_stop_ceiling.to_numpy()
    zero = np.zeros(len(panel))
    for stress in STRESSES:
        panel[f'rounded_lower_{stress}'], _ = shortfall_bounds(
            awards, tenders, rate, zero, bounds, stress / 100)
    panel['rounded_proration_lower'], _ = shortfall_bounds(awards, tenders, rate, zero, np.ones(len(panel)))
    if np.any(np.abs(panel['rounded_lower_100'] - panel['nearest_lot_lower']) > 1e-8):
        raise AssertionError('The extension changed the original full-withdrawal specification')
    return panel


def summarize(label, panel):
    screened = panel.loc[panel.book_passes]
    known_at_any_yield = panel.other_tender_cover.lt(1 - TOL)
    material_rounded = panel.rounded_lower_100.ge(MATERIAL - TOL)
    material_exact = panel.lower_100.ge(MATERIAL - TOL)
    return {'group': label, 'auctions': len(panel), 'screened': len(screened),
            'bid_to_cover': panel.bid_to_cover_ratio.mean(), 'dealer_share': panel.dealer_share.mean(),
            'other_cover': panel.other_tender_cover.mean(), 'other_tenders_insufficient': int(known_at_any_yield.sum()),
            'screened_exact': int(screened.lower_100.ge(MATERIAL - TOL).sum()),
            'screened_exact_rate': screened.lower_100.ge(MATERIAL - TOL).mean(),
            'screened_rounded': int(screened.rounded_lower_100.ge(MATERIAL - TOL).sum()),
            'screened_rounded_rate': screened.rounded_lower_100.ge(MATERIAL - TOL).mean(),
            'screened_proration_only': int(screened.rounded_proration_lower.ge(MATERIAL - TOL).sum()),
            'eligible_any_yield_but_rounded_material_at_stop': int((~known_at_any_yield & material_rounded).sum()),
            'material_exact_any_cover': int(material_exact.sum()), 'material_rounded_any_cover': int(material_rounded.sum()),
            'screened_dealer_share': screened.dealer_share.mean(),
            'screened_average_exact_lower': screened.lower_100.mean(),
            'screened_average_rounded_lower': screened.rounded_lower_100.mean(),
            'screened_average_upper': screened.upper_100.mean(),
            'screened_total_par_bn': screened.comp_accepted.sum() / 1e9,
            'screened_exact_lower_bn': screened.comp_accepted.mul(screened.lower_100).sum() / 1e9,
            'screened_rounded_lower_bn': screened.comp_accepted.mul(screened.rounded_lower_100).sum() / 1e9}


def scenarios(label, panel):
    selected = panel.loc[panel.book_passes]
    results = []
    for stress in STRESSES:
        for variant in ('lower', 'rounded_lower'):
            bound = selected[f'{variant}_{stress}']
            results.append({'group': label, 'withdrawal_pct': stress, 'variant': variant,
                            'screened': len(selected), 'material': int(bound.ge(MATERIAL - TOL).sum()),
                            'rate': bound.ge(MATERIAL - TOL).mean(), 'mean_lower': bound.mean()})
    return results


def bootstrap_values(panel, calendar, bound):
    screened = panel.loc[panel.book_passes].copy()
    screened['hit'] = screened[bound].ge(MATERIAL - TOL).astype(int)
    screened['n'] = 1
    counts = screened.groupby('month')[['hit', bound, 'n']].sum()
    return counts.reindex(calendar, fill_value=0).to_numpy()


def block_intervals(pool, bill, nominal, length, label):
    calendar = pd.period_range(bill.month.min(), bill.month.max(), freq='M').astype(str)
    results = []
    for bound in ('lower_100', 'rounded_lower_100'):
        # The same calendar and seed reproduce paired draws for both products.
        arrays = [bootstrap_values(group, calendar, bound) for group in (bill, nominal)]
        draws = []
        for values in arrays:
            jobs = [pool.submit(bootstrap_chunk, values, length, 418267 + i, 4000) for i in range(12)]
            draws.append(np.concatenate([job.result()[:, 0] for job in jobs]))
        rates = [*draws, draws[0] - draws[1]]
        for series, values in zip(('bills', 'nominal', 'bills minus nominal'), rates):
            low, high = np.quantile(values[np.isfinite(values)], [.025, .975])
            results.append({'group': label, 'series': series, 'bound': bound, 'block_months': length,
                            'draws': len(values), 'lo': low, 'hi': high})
    return results


def lp_records(panel):
    records = []
    for row in panel.to_dict('records'):
        q = row['comp_accepted']
        records.append((np.array([row[key] for key in AWARDS]) / q,
                        np.array([row[key] for key in TENDERS]) / q, row['allocation_pctage'] / 100,
                        row['quantile_stop_floor'], row['quantile_stop_ceiling'],
                        [(row[f'lower_{k}'], row[f'upper_{k}']) for k in STRESSES]))
    return records


def brute_rounding_floor(ticks):
    # Directly enumerate up to ten times the longest possible period.
    lots = np.arange(1, 200001, dtype=np.int64)
    whole, remainder = np.divmod(lots * ticks, 10000)
    rounded = np.maximum(1, whole + (remainder > 5000))
    return abs(float(np.min(rounded / lots)) - lot_rounding_floor(ticks))


def main(workers):
    out = HERE / 'results'
    out.mkdir(exist_ok=True)
    early, audit_early = early_panel()
    december, audit_dec = december_panel()
    original = pd.concat([pd.read_csv(HERE.parent / 'results' / period / 'auction_bounds.csv')
                          for period in ('historical', 'validation')], ignore_index=True)
    original['month'] = original.auction_date.str[:7]
    original['year'] = original.auction_date.str[:4].astype(int)
    population = extend_rounding(pd.concat([early, original, december], ignore_index=True))
    bills = population.loc[population['product'].eq('bills')].sort_values(KEY)
    if bills.duplicated(KEY).any():
        raise AssertionError('Duplicate bill auction keys')
    original_bill = bills[bills.year.between(2009, 2025)]
    verify_bill = bills[bills.month.between('2026-01', '2026-11')]
    fresh_early = bills[bills.year.lt(2009)]
    fresh_december = bills[bills.month.eq('2026-12')]
    original_coupon = population[population.year.between(2009, 2025) & population['product'].eq('nominal')]
    verify_coupon = population[population.month.between('2026-01', '2026-11') & population['product'].eq('nominal')]
    cohorts = [('bills early', fresh_early), ('bills historical', original_bill), ('bills Jan-Nov', verify_bill),
               ('bills December', fresh_december), ('bills 2026 combined', bills[bills.year.eq(2026)]),
               ('nominal historical', original_coupon), ('nominal Jan-Nov', verify_coupon)]
    breakdowns = []
    for label, group in cohorts[:4]:
        for column in ('year', 'tenor', 'reopening'):
            breakdowns.extend((f'{label} {column}={key}', g) for key, g in group.groupby(column))
        breakdowns.append((f'{label} regular 4/13/26 week', group[group.tenor.isin(FREQUENT_BILLS)]))
    breakdowns.append(('bills June 2009 to 2025', original_bill[original_bill.month.ge('2009-06')]))
    for label, start, end in (('2003-2007', '2003-01', '2007-12'), ('2008', '2008-01', '2008-12'),
                              ('2009-2013', '2009-01', '2013-12'), ('2014-2019', '2014-01', '2019-12'),
                              ('2020-2022', '2020-01', '2022-12'), ('2023-2025', '2023-01', '2025-12')):
        breakdowns.append((f'bills era {label}', bills[bills.month.between(start, end)]))
    for label, start, end in (('historical', '2009-01', '2025-12'), ('Jan-Nov', '2026-01', '2026-11')):
        breakdowns.append((f'tips {label}', population[population['product'].eq('tips')
                                                     & population.month.between(start, end)]))
    estimates = pd.DataFrame([summarize(label, group) for label, group in cohorts + breakdowns])
    estimates.to_csv(out / 'cohorts.csv', index=False)
    pd.DataFrame([row for label, group in cohorts for row in scenarios(label, group)]).to_csv(
        out / 'withdrawals.csv', index=False)

    needed = ['product', 'source', 'auction_date', 'cusip', 'tenor', 'reopening', 'comp_accepted',
              'comp_tendered', *AWARDS, *TENDERS, 'bid_to_cover_ratio', 'allocation_pctage',
              'stop', 'median', 'low', 'dealer_share', 'other_tender_cover', 'raw_bound',
              'quantile_stop_floor', 'quantile_stop_ceiling', 'book_passes', 'rounded_proration_lower',
              *[f'{bound}_{stress}' for stress in STRESSES for bound in ('lower', 'upper', 'rounded_lower')]]
    bills.to_csv(out / 'bill_auction_estimates.csv', columns=needed, index=False)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        ci = block_intervals(pool, original_bill, original_coupon, 12, 'historical')
        ci.extend(block_intervals(pool, verify_bill, verify_coupon, 3, 'Jan-Nov 2026'))
        records = lp_records(bills)
        lp_jobs = [pool.submit(check_real_chunk, records[i::12]) for i in range(12)]
        rates = np.unique(np.r_[1, 17, 100, 1000, 3333, 5000, 5001, 9500, 9999, 10000,
                                np.rint(np.linspace(1, 10000, 301))]).astype(int)
        grid_error = max(pool.map(brute_rounding_floor, rates, chunksize=4))
        lp = [job.result() for job in lp_jobs]
    intervals = pd.DataFrame(ci)
    intervals.to_csv(out / 'joint_bootstrap.csv', index=False)
    audit = {'early_source': audit_early, 'december_source': audit_dec,
             'bill_auctions': len(bills), 'bill_lp_endpoints': sum(count for count, _ in lp),
             'maximum_lp_error': max(diff for _, diff in lp), 'rates_enumerated': len(rates),
             'lots_enumerated_per_rate': 200000, 'maximum_lot_floor_error': grid_error,
             'cpu_workers': workers}
    if audit['maximum_lp_error'] > 1e-8 or grid_error > 1e-12:
        raise AssertionError(audit)
    (out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(estimates.head(len(cohorts)).to_string(index=False), flush=True)
    print(intervals.to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    main(args.workers)
