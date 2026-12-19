"""Treasury fixed-book stress study. Run from this directory or pass absolute paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd

from bounds import marginal_award_interval, nearest_lot_floor, shortfall_bounds, total_tender_bound

GROUPS = ('primary_dealer', 'direct_bidder', 'indirect_bidder')
AWARDS = [f'{group}_accepted' for group in GROUPS]
TENDERS = [f'{group}_tendered' for group in GROUPS]
TERMS = ('2-Year', '3-Year', '5-Year', '7-Year', '10-Year', '20-Year', '30-Year')
STRESSES = (25, 50, 75, 100)
MATERIAL = .05
TOL = 1e-10
BASE = Path(__file__).resolve().parent
V2_NAMES = {
    'comp_auction_close_date': 'auction_date',
    'inflation_protected': 'inflation_index_security',
    'cash_management_bill': 'cash_management_bill_cmb',
    'allotted_high_pctage_decimals': 'allocation_pctage_decimals',
    'prim_deal_comp_par_awarded': 'primary_dealer_accepted',
    'prim_deal_comp_par_recog': 'primary_dealer_tendered',
    'dir_bid_comp_par_awarded': 'direct_bidder_accepted',
    'dir_bid_comp_par_recog': 'direct_bidder_tendered',
    'indir_bid_comp_par_awarded': 'indirect_bidder_accepted',
    'indir_bid_comp_par_recog': 'indirect_bidder_tendered',
    'med_yield': 'avg_med_yield',
    'high_rate': 'high_discnt_rate',
    'med_rate': 'avg_med_discnt_rate',
    'low_rate': 'low_discnt_rate',
}
KEY = ['auction_date', 'cusip']


def load_v2(path):
    raw = path.read_bytes()
    payload = json.loads(raw)
    frame = pd.DataFrame(payload['data'])
    if len(frame) != payload['meta']['total-count'] or payload['meta']['total-pages'] != 1:
        raise ValueError('The replacement Treasury extract is incomplete')
    frame = frame.rename(columns=V2_NAMES)
    if frame.duplicated(KEY).any():
        raise ValueError('Nonunique auction key in replacement Treasury extract')
    frame['allocation_pctage'] = frame.allotted_pctage_high_yield.where(
        frame.security_type.ne('Bill'), frame.allotted_pctage_high_rate)
    frame['comp_accepted'] = pd.to_numeric(frame.subtot_comp_inside_awrd, errors='coerce').add(
        pd.to_numeric(frame.subtot_comp_outside_awrd, errors='coerce').fillna(0))
    frame['comp_tendered'] = pd.to_numeric(frame.subtot_comp_inside_recog, errors='coerce').add(
        pd.to_numeric(frame.subtot_comp_outside_recog, errors='coerce').fillna(0))
    frame['auction_format'] = 'Single-Price'  # 31 CFR § 356.20(d), Treasury auction FAQ
    frame['source'] = 'Fiscal Data v2'
    return frame, hashlib.sha256(raw).hexdigest()


def load_panel(path, latest, v2_path=None):
    raw = path.read_bytes()
    payload = json.loads(raw)
    frame = pd.DataFrame(payload['data'])
    if len(frame) != payload['meta']['total-count'] or payload['meta']['total-pages'] != 1:
        raise ValueError('The raw Treasury extract is incomplete')
    if frame.duplicated(KEY).any():
        raise ValueError('Nonunique auction key')

    columns = AWARDS + TENDERS + [
        'comp_accepted', 'comp_tendered', 'offering_amt', 'bid_to_cover_ratio',
        'allocation_pctage', 'allocation_pctage_decimals', 'high_yield', 'avg_med_yield', 'low_yield',
        'high_discnt_rate', 'avg_med_discnt_rate', 'low_discnt_rate',
    ]
    frame = frame.loc[frame.auction_date.le(latest)].copy()
    frame['source'] = 'Fiscal Data legacy'
    audit = {'source_sha256': hashlib.sha256(raw).hexdigest(),
             'raw_snapshot_rows': len(payload['data'])}
    frame[columns] = frame[columns].apply(pd.to_numeric, errors='coerce')
    if v2_path is not None:
        updated, audit['v2_sha256'] = load_v2(v2_path)
        updated = updated.loc[updated.auction_date.le(latest)].copy()
        updated[columns] = updated[columns].apply(pd.to_numeric, errors='coerce')
        legacy = frame.merge(updated, on=KEY, suffixes=('_legacy', '_v2'))
        compared = AWARDS + TENDERS + ['comp_accepted', 'comp_tendered', 'allocation_pctage',
                                      'bid_to_cover_ratio', 'high_yield', 'avg_med_yield', 'low_yield',
                                      'high_discnt_rate', 'avg_med_discnt_rate', 'low_discnt_rate']
        differences = {}
        for field in compared:
            old, new = legacy[f'{field}_legacy'], legacy[f'{field}_v2']
            differences[field] = int((old.notna() & new.notna() & ~np.isclose(old, new, rtol=0)).sum())
        audit['v2_rows_through_cutoff'] = len(updated)
        audit['v2_legacy_key_overlap'] = len(legacy)
        audit['v2_nonmissing_field_conflicts'] = {field: n for field, n in differences.items() if n}
        frame = pd.concat([frame, updated.reindex(columns=frame.columns)], ignore_index=True)
        frame = frame.drop_duplicates(KEY, keep='last').copy()

    frame['tenor'] = frame.original_security_term
    frame['auction_tenor'] = frame.security_term.where(frame.security_term.isin(TERMS), frame.tenor)
    frame['year'] = frame.auction_date.str[:4].astype(int)
    frame['month'] = frame.auction_date.str[:7]
    frame['era'] = pd.cut(frame.year, [2008, 2013, 2019, 2022, 2025, 2026],
                          labels=['2009-2013', '2014-2019', '2020-2022', '2023-2025', '2026'])
    audit['rows_through_cutoff'] = len(frame)
    return frame, audit


def select_panel(frame, product):
    is_coupon = frame.security_type.isin(['Note', 'Bond'])
    if product == 'nominal':
        eligible = (is_coupon & frame.inflation_index_security.eq('No')
                    & frame.floating_rate.eq('No') & frame.tenor.isin(TERMS))
    elif product == 'tips':
        eligible = is_coupon & frame.inflation_index_security.eq('Yes')
    else:
        eligible = frame.security_type.eq('Bill') & frame.cash_management_bill_cmb.eq('No')

    selected = frame.loc[eligible].copy()
    if product == 'bills':
        selected['tenor'] = selected.security_term
        selected['auction_tenor'] = selected.security_term
    audit = {'candidate_rows': len(selected)}
    yield_fields = (['high_discnt_rate', 'avg_med_discnt_rate', 'low_discnt_rate']
                    if product == 'bills' else ['high_yield', 'avg_med_yield', 'low_yield'])
    selected[['stop', 'median', 'low']] = selected[yield_fields].to_numpy()
    required = AWARDS + TENDERS + ['comp_accepted', 'comp_tendered', 'allocation_pctage',
                                  'bid_to_cover_ratio', 'stop', 'median', 'low']
    filters = [
        ('nonstandard_or_small', selected.auction_format.ne('Single-Price')
         | selected.announcemt_date.isin(['null', '']) | selected.announcemt_date.isna()
         | selected.announcemt_date.ge(selected.auction_date)
         | ~selected.offering_amt.ge(1e9)),
        ('missing_or_invalid', selected[required].isna().any(axis=1)
         | selected.comp_accepted.le(0) | selected.allocation_pctage.le(0)
         | selected.allocation_pctage.gt(100) | selected.low.gt(selected['median'])
         | selected['median'].gt(selected.stop) | selected[AWARDS + TENDERS].lt(0).any(axis=1)
         | (selected[TENDERS].to_numpy() < selected[AWARDS].to_numpy()).any(axis=1)),
        ('competitive_totals_do_not_reconcile',
         selected[AWARDS].sum(axis=1).ne(selected.comp_accepted)
         | selected[TENDERS].sum(axis=1).ne(selected.comp_tendered)),
    ]
    exclusions = []
    for reason, mask in filters:
        removed = selected.loc[mask.reindex(selected.index), ['auction_date', 'cusip', 'tenor']].copy()
        removed['reason'] = reason
        exclusions.append(removed)
        audit[reason] = len(removed)
        selected = selected.drop(removed.index)

    selected = selected.sort_values(['auction_date', 'cusip']).copy()
    audit['included'] = len(selected)
    return selected, audit, pd.concat(exclusions, ignore_index=True)


def measure(panel):
    q = panel.comp_accepted.to_numpy()[:, None]
    awards = panel[AWARDS].to_numpy() / q
    tenders = panel[TENDERS].to_numpy() / q
    p = panel.allocation_pctage.to_numpy() / 100
    lo, hi = marginal_award_interval(panel.low, panel['median'], panel.stop)
    zero, one = np.zeros(len(panel)), np.ones(len(panel))
    panel['dealer_share'] = awards[:, 0]
    panel['other_tender_cover'] = tenders[:, 1:].sum(axis=1)
    panel['raw_bound'] = total_tender_bound(awards, tenders, 1.0)
    panel['pro_lower'], panel['pro_upper'] = shortfall_bounds(awards, tenders, p, zero, one)
    for stress in STRESSES:
        panel[f'lower_{stress}'], panel[f'upper_{stress}'] = shortfall_bounds(
            awards, tenders, p, lo, hi, stress / 100)
        if np.any(panel[f'lower_{stress}'] + TOL < total_tender_bound(awards, tenders, stress / 100)):
            raise AssertionError('The tighter bound lost information')

    # Apply lower effective proration, preserving only the ceiling on stop awards.
    panel['release_precision_lower'], _ = shortfall_bounds(
        awards, tenders, np.maximum(p - .0001, .0001), zero, hi)
    panel['effective_95pct_lower'], _ = shortfall_bounds(awards, tenders, .95 * p, zero, hi)
    panel['effective_two_thirds_lower'], _ = shortfall_bounds(
        awards, tenders, 2 * p / 3, zero, hi)
    panel['nearest_lot_lower'], _ = shortfall_bounds(
        awards, tenders, nearest_lot_floor(p), zero, hi)
    panel['extra_one_pct_lower'] = (panel.lower_100 - .01).clip(lower=0)
    panel['book_passes'] = panel.bid_to_cover_ratio.ge(2) & panel.other_tender_cover.ge(1 - TOL)
    panel['material'] = panel.lower_100.ge(MATERIAL - TOL)
    panel['prior_median'] = panel.groupby('tenor').bid_to_cover_ratio.transform(
        lambda series: series.shift().rolling(24, min_periods=24).median())
    panel['quantile_stop_ceiling'] = hi
    panel['quantile_stop_floor'] = lo
    if np.any(panel.lower_100 + TOL < panel.pro_lower) or np.any(panel.upper_100 > panel.dealer_share + TOL):
        raise AssertionError('Proration and quantile intervals are not nested')
    return panel


def summarize(label, panel):
    screened = panel.loc[panel.book_passes]
    return {
        'group': label, 'auctions': len(panel), 'screened': len(screened),
        'total_par_bn': panel.comp_accepted.sum() / 1e9,
        'mean_cover': panel.bid_to_cover_ratio.mean(),
        'mean_other_cover': panel.other_tender_cover.mean(),
        'mean_proration': panel.allocation_pctage.mean() / 100,
        'mean_dealer_share': panel.dealer_share.mean(),
        'mean_raw_bound': panel.raw_bound.mean(),
        'mean_pro_lower': panel.pro_lower.mean(), 'mean_pro_upper': panel.pro_upper.mean(),
        'mean_lower': panel.lower_100.mean(), 'mean_upper': panel.upper_100.mean(),
        'positive_rate': panel.lower_100.gt(TOL).mean(),
        'material': int(panel.material.sum()), 'material_rate': panel.material.mean(),
        'all_yield_gap_rate': panel.raw_bound.gt(TOL).mean(),
        'screened_material': int(screened.material.sum()),
        'screened_material_rate': screened.material.mean(),
        'screened_pro_material_rate': screened.pro_lower.ge(MATERIAL - TOL).mean(),
        'screened_material_par_weighted': (
            screened.comp_accepted.mul(screened.material).sum() / screened.comp_accepted.sum()
            if len(screened) else np.nan),
        'screened_lower_bn': screened.comp_accepted.mul(screened.lower_100).sum() / 1e9,
        'median_below_stop_rate': panel.quantile_stop_ceiling.eq(.5).mean(),
    }


def sensitivity(label, panel):
    results = []

    def record(scenario, bound, mask, cutoff=MATERIAL):
        sample = panel.loc[mask]
        values = sample[bound]
        results.append({'group': label, 'scenario': scenario, 'auctions': len(sample),
                        'cutoff': cutoff, 'mean_lower': values.mean(),
                        'rate': values.ge(cutoff - TOL).mean()})

    for stress in STRESSES:
        record(f'{stress}% withdrawal', f'lower_{stress}', panel.book_passes)
    for column in ('raw_bound', 'pro_lower', 'release_precision_lower', 'extra_one_pct_lower',
                   'effective_95pct_lower', 'effective_two_thirds_lower', 'nearest_lot_lower'):
        record(column, column, panel.book_passes)
    for cover in (1.75, 2.25, 2.50):
        record(f'bid-to-cover >= {cover}', 'lower_100',
               panel.bid_to_cover_ratio.ge(cover) & panel.other_tender_cover.ge(1 - TOL))
    for cutoff in (.01, .025, .10):
        record(f'material cutoff {cutoff:.1%}', 'lower_100', panel.book_passes, cutoff)
    record('prior same-tenor median', 'lower_100',
           panel.bid_to_cover_ratio.ge(panel.prior_median) & panel.other_tender_cover.ge(1 - TOL))
    record('exclude March-June 2020', 'lower_100',
           panel.book_passes & ~panel.month.between('2020-03', '2020-06'))
    record('offering >= $5 billion', 'lower_100', panel.book_passes & panel.offering_amt.ge(5e9))
    return results


def bootstrap_chunk(month_values, length, seed, reps):
    rng = np.random.default_rng(seed)
    months = len(month_values)
    starts = rng.integers(0, months, size=(reps, (months + length - 1) // length))
    index = (starts[..., None] + np.arange(length)).reshape(reps, -1)[:, :months] % months
    totals = month_values[index].sum(axis=1)
    return totals[:, :2] / totals[:, [2]]


def bootstrap(panel, lengths, workers):
    sample = panel.loc[panel.book_passes].copy()
    sample['events'] = sample.material.astype(int)
    sample['n'] = 1
    calendar = pd.period_range(panel.month.min(), panel.month.max(), freq='M').astype(str)
    data = sample.groupby('month')[['events', 'lower_100', 'n']].sum().reindex(calendar, fill_value=0)
    output = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for length in lengths:
            futures = [pool.submit(bootstrap_chunk, data.to_numpy(), length, 918241 + k, 2000)
                       for k in range(12)]
            draws = np.concatenate([future.result() for future in futures])
            confidence = np.quantile(draws, [.025, .975], axis=0)
            output.append({'block_months': length, 'replications': len(draws),
                           'rate_low': confidence[0, 0], 'rate_high': confidence[1, 0],
                           'mean_low': confidence[0, 1], 'mean_high': confidence[1, 1]})
    return output


def run(path, out, scope, workers, v2_path):
    latest = '2025-12-31' if scope == 'historical' else '2026-11-30'
    frame, audit = load_panel(path, latest, v2_path if scope == 'validation' else None)
    panels = {}
    all_exclusions = []
    for product in ('nominal', 'tips', 'bills'):
        eligible, counts, exclusions = select_panel(frame, product)
        panels[product] = measure(eligible)
        audit[product] = counts
        all_exclusions.append(exclusions.assign(product=product))

    out.mkdir(parents=True, exist_ok=True)
    selected = {name: panel.loc[panel.year.eq(2026)].copy() if scope == 'validation' else panel
                for name, panel in panels.items()}
    nominal = selected['nominal']
    cuts = [(scope, nominal)]
    for by in ('era', 'tenor', 'auction_tenor', 'reopening', 'year'):
        cuts.extend((f'{by}:{key}', group) for key, group in nominal.groupby(by, observed=True))
    cuts.extend((name, selected[name]) for name in ('tips', 'bills'))
    summaries = [summarize(label, group) for label, group in cuts]
    results = pd.DataFrame(summaries)
    results.to_csv(out / 'summary.csv', index=False)
    specs = [*sensitivity(scope, nominal), *sensitivity('bills', selected['bills']),
             *sensitivity('tips', selected['tips'])]
    pd.DataFrame(specs).to_csv(out / 'sensitivity.csv', index=False)
    pd.concat(all_exclusions, ignore_index=True).to_csv(out / 'exclusions_through_cutoff.csv', index=False)
    pd.concat([panel.assign(product=name) for name, panel in selected.items()], ignore_index=True).to_csv(
        out / 'auction_bounds.csv', index=False, columns=[
            'product', 'source', 'auction_date', 'cusip', 'tenor', 'auction_tenor', 'reopening',
            'offering_amt', 'comp_accepted',
            'comp_tendered', *AWARDS, *TENDERS, 'bid_to_cover_ratio', 'allocation_pctage',
            'stop', 'median', 'low', 'dealer_share', 'other_tender_cover', 'raw_bound', 'pro_lower',
            'pro_upper', 'prior_median', 'book_passes', 'material', 'quantile_stop_floor',
            'quantile_stop_ceiling', 'release_precision_lower', 'effective_95pct_lower',
            'effective_two_thirds_lower', 'nearest_lot_lower', 'extra_one_pct_lower',
            'pdf_filenm_comp_results',
            *[f'{endpoint}_{stress}' for stress in STRESSES for endpoint in ('lower', 'upper')],
        ])
    confidence = bootstrap(nominal, (6, 12, 24) if scope == 'historical' else (3,), workers)
    bill_confidence = bootstrap(selected['bills'], (12,) if scope == 'historical' else (3,), workers)
    pd.concat([pd.DataFrame(confidence).assign(product='nominal'),
               pd.DataFrame(bill_confidence).assign(product='bills')], ignore_index=True).to_csv(
                   out / 'bootstrap.csv', index=False)
    audit['scope'] = scope
    audit['latest_auction_date'] = latest
    audit['workers'] = workers
    (out / 'data_audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(results.head(6).to_string(index=False), flush=True)
    print(pd.DataFrame(confidence).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope', choices=('historical', 'validation'))
    parser.add_argument('--input', type=Path, default=BASE / 'auctions_raw.json')
    parser.add_argument('--input-v2', type=Path, default=BASE / 'auctions_2026_v2_raw.json')
    parser.add_argument('--out', type=Path, default=BASE / 'results')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    args = parser.parse_args()
    run(args.input, args.out / args.scope, args.scope, args.workers, args.input_v2)
