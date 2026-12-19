# Replicating the Treasury bill study

The companion manuscript reports the bill extension and retains the original nominal coupon result. The [bill design](DESIGN.md) records the analysis decisions before the early archive and December releases were examined. The [original protocol](../PROTOCOL.md) documents the coupon test that motivated the extension. The [additional robustness design](ROBUSTNESS_DESIGN.md) specifies the withdrawal and coverage grids, information benchmarks, calendar and tenor checks, and comparable-auction pairs.

## Main result

| Bill cohort | Included | Passed quantity screen | Material at exact proration | Material after nearest-lot rounding |
|---|---:|---:|---:|---:|
| Early archive and 2008 | 894 | 7 | 6 | 2 |
| 2009–2025 | 3,473 | 665 | 302 | 220 |
| January–November 2026 | 296 | 108 | 42 | 17 |
| December 1–16, 2026 | 14 | 4 | 1 | 0 |

The conservative rates in the two main bill cohorts were 33.1% and 15.7%. Joint calendar-block intervals for the bill-minus-coupon rounded-rate differences were 12.6–24.4 percentage points historically and 5.3–19.7 in January–November 2026. A zero lower bound leaves a shortfall at the stop uncertified.

## Reproduce the analysis

From the project directory, run the underlying study and its independent simulation. Python 3.15.2, NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1 were used.

```powershell
python -B study.py historical --workers 12
python -B study.py validation --workers 12
python -B validate.py --workers 12
```

Then run the extension from the same directory. The supplied archive has the original PDFs. The extraction uses pypdf 6.5.0, installed locally in `bill_extension/.pdf_parser` or available in your Python environment. The analysis uses the saved source snapshots and can run offline.

```powershell
python -B bill_extension/archive.py --extract --workers 12
python -B bill_extension/analyze_bills.py --workers 12
python -B bill_extension/robustness.py --workers 12
```

To reconstruct the archive from its official index when online, add `--download` to the first extension command. This requests only the linked Treasury PDFs for weekly-tenor bills. The four saved Fiscal Data snapshots and the archival sources are listed below. [Historical Treasury PDFs](https://treasurydirect.gov/auctions/auction-previous-announcements-results/additional-results-press-releases/), [Treasury Fiscal Data API documentation](https://fiscaldata.treasury.gov/api-documentation/).

| File | Field-date range | Official source |
|---|---|---|
| `early_auctions_raw.json` | May 2003–December 2008, bills | `v1/accounting/od/auctions_query` |
| `additional_results_index.html` | Treasury's historical 2003–2008 report index | TreasuryDirect historical additional results |
| `early_bidder_tables.csv` | 770 matched regular bills | Linked PDFs, one source URL per auction |
| `december_2026_raw.json` | December 1–16, 2026 | `v1/accounting/od/treasury_securities_auctions_v2` |
| `../auctions_raw.json` | January 2009–November 2026, incomplete after migration | `v1/accounting/od/auctions_query` |
| `../auctions_2026_v2_raw.json` | October 1–November 30, 2026 | `v1/accounting/od/treasury_securities_auctions_v2` |

The `results` folder contains auction-level bounds, cohort and robustness tables, joint bootstrap intervals and exclusions. `results/audit.json` records input digests, source reconciliation and numerical checks. The independent solver reproduced 37,416 endpoints in the bill panel. The separate lot-floor check enumerated up to 200,000 lot sizes at each of 307 selected proration rates. The historical PDFs are stored with their original file names under `archive_pdfs`.

## Additional robustness outputs

| File in `results` | Contents |
|---|---|
| `robustness_thresholds.csv` | All coverage and materiality combinations, including denominators and case counts |
| `robustness_withdrawal_curve.csv` | 101 withdrawal fractions in both periods under exact and nearest-lot proration |
| `robustness_withdrawal_minimum.csv` | Attainable 5% withdrawal thresholds and their quartiles |
| `robustness_information.csv` | The contribution of proration and quantiles, including par-weighted statistics |
| `robustness_leave_one_out.csv` | Every year or month omission in the corresponding window |
| `robustness_block_sensitivity.csv` | Six bootstrap settings with 48,000 draws each |
| `robustness_comparable_pairs.csv` and `robustness_pair_examples.csv` | All-pair counts and the largest contrast in each window |
| `robustness_tenor_detail.csv` and `robustness_tenor_standardization.csv` | Within-term results, weights, and standardized incidence |

The manuscript plots these data directly in TikZ and PGFPlots. It also retains the earlier allocation checks and cohort counts derived by `study.py` and `analyze_bills.py`.
