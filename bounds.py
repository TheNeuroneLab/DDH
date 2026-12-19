"""Fixed-book shortfall bounds in units of the original competitive allotment."""

from functools import lru_cache
from math import gcd

import numpy as np


@lru_cache(maxsize=10000)
def lot_rounding_floor(rate_ticks):
    """Smallest effective proration on an integer-lot grid, with ties rounded down."""
    if not 1 <= rate_ticks <= 10000:
        raise ValueError('Expected positive proration in hundredths of a percentage point')
    period = 10000 // gcd(rate_ticks, 10000)
    lots = np.arange(1, 2 * period + 1, dtype=np.int64)
    awarded = (2 * rate_ticks * lots + 9999) // 20000
    # A second period covers residues for which the one-lot minimum binds initially.
    return float(np.min(np.maximum(1, awarded) / lots))


def nearest_lot_floor(proration):
    rate_ticks = np.rint(proration * 10000).astype(int)
    if not np.allclose(proration, rate_ticks / 10000, rtol=0, atol=1e-10):
        raise ValueError('The nearest-lot calculation requires exact announced rate precision')
    return np.array([lot_rounding_floor(int(ticks)) for ticks in rate_ticks])


def marginal_award_interval(low, median, stop):
    """Closed interval implied by the accepted-par 5th and 50th percentiles."""
    lower = np.where(low == stop, 0.95, np.where(median == stop, 0.50, 0.0))
    upper = np.where(median < stop, 0.50, np.where(low < stop, 0.95, 1.0))
    return lower, upper


def total_tender_bound(awards, tenders, withdrawal):
    """Lower bound without any information about bid yields; dealer is column 0."""
    weights = np.array([1.0 - withdrawal, 1.0, 1.0])
    return np.maximum(0.0, awards.sum(axis=-1) - tenders @ weights)


def shortfall_bounds(awards, tenders, proration, marginal_lower, marginal_upper,
                     withdrawal=1.0):
    """Dealer, direct, indirect columns; all amounts divided by competitive awards.

    Optimize the weighted unfilled quantity at the stop over a box with a sum
    restriction. The direct and indirect variables have the same weight. Endpoints
    are sharp in closure with divisible bids, exact proration and inactive caps.
    """
    odds = (1.0 - proration) / proration
    group_capacity = np.minimum(awards * odds[..., None], tenders - awards)
    capacity_dealer = group_capacity[..., 0]
    capacity_other = group_capacity[..., 1:].sum(axis=-1)
    reserve_floor = odds * marginal_lower
    reserve_ceiling = np.minimum(odds * marginal_upper,
                                 capacity_dealer + capacity_other)
    if np.any(reserve_floor > reserve_ceiling + 1e-8):
        raise ValueError("Disclosure constraints have an empty continuous feasible set")

    # When maximizing reserves use non-primary bids first, as they survive in full.
    max_other = np.minimum(reserve_ceiling, capacity_other)
    max_reserve = max_other + (1.0 - withdrawal) * (reserve_ceiling - max_other)
    # For the minimum put as much of the required marginal mass in dealer bids.
    min_dealer = np.minimum(reserve_floor, capacity_dealer)
    min_reserve = reserve_floor - withdrawal * min_dealer

    exposure = withdrawal * awards[..., 0]
    lower = np.maximum(0.0, exposure - max_reserve)
    upper = np.maximum(0.0, exposure - min_reserve)
    return lower, upper
