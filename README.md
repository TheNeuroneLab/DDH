<div align="center">

<h1>DDH</h1>
<h3>Dealer Dependence in Highly Covered Treasury Bill Auctions</h3>

<p>Empirical research and replication package for measuring dealer dependence at the Treasury auction clearing rate.</p>

<p>
  <img alt="Python 3.15.2" src="https://img.shields.io/badge/Python-3.15.2-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white">
  <img alt="4,677 bill auctions" src="https://img.shields.io/badge/Bill%20auctions-4%2C677-0F766E?style=flat-square">
  <img alt="Offline replication" src="https://img.shields.io/badge/Replication-Offline-475569?style=flat-square">
</p>

[Overview](#overview) · [Key findings](#key-findings) · [Quick start](#quick-start) · [Repository guide](#repository-guide) · [Data and validation](#data-and-validation)

</div>

---

## Overview

Can a highly covered U.S. Treasury bill auction fill its competitive allotment at the published clearing rate if primary dealers reduce their own-account bids?

DDH combines bidder totals, marginal proration and awarded-rate quantiles to bound the quantity of demand that can replace dealer bids at the clearing rate. The analysis develops sharp bounds for divisible bids and a conservative lower bound that accounts for lot rounding and fixed bidder caps.

The empirical panel covers **4,677 regular bill auctions** from 2003 through December 16, 2026, including bidder statistics recovered from **513 official Treasury archival releases**. Nominal Treasury notes and bonds provide the underlying comparison.

> [!IMPORTANT]
> The estimates measure shortfalls at the published clearing rate under a fixed-book withdrawal of primary-dealer own-account bids. Customer bids remain available, and the actual competitive allotment is the target.

## Key findings

Among highly covered auctions with sufficient direct and indirect tenders across submitted rates, the following counts certify a minimum competitive allotment shortfall of at least 5% after full dealer withdrawal and conservative lot rounding.

| Bill cohort | Included auctions | Qualifying auctions | Material shortfall | Incidence |
| --- | ---: | ---: | ---: | ---: |
| 2003–2008 | 894 | 7 | 2 | 28.6% |
| **2009–2025** | **3,473** | **665** | **220** | **33.1%** |
| **Jan–Nov 2026** | **296** | **108** | **17** | **15.7%** |
| Dec 1–16, 2026 | 14 | 4 | 0 | 0.0% |

Qualifying auctions have a reported bid-to-cover ratio of at least 2 and sufficient direct and indirect competitive tenders to fill the competitive allotment across all submitted rates. The early and December cohorts have small qualifying samples and serve as descriptive checks. The corresponding nominal coupon incidence rates are 15.2% in 2009–2025 and 4.1% in January–November 2026.

[Full cohort estimates](bill_extension/results/cohorts.csv) · [Joint bootstrap intervals](bill_extension/results/joint_bootstrap.csv) · [Robustness tables](bill_extension/results/)

## Quick start

### 1. Install the environment

The package was developed with Python 3.15.2. Dependencies are pinned to the versions used in the analysis.

```bash
git clone https://github.com/TheNeuroneLab/DDH.git
cd DDH
python -m pip install -r requirements.txt
```

### 2. Run the underlying study

```bash
python -B study.py historical --workers 12
python -B study.py validation --workers 12
python -B validate.py --workers 12
```

### 3. Run the bill extension and robustness checks

```bash
python -B bill_extension/archive.py --extract --workers 12
python -B bill_extension/analyze_bills.py --workers 12
python -B bill_extension/robustness.py --workers 12
```

> [!TIP]
> All saved Treasury snapshots, archival PDFs and analysis outputs are included for offline reproduction after dependency installation. Adjust `--workers` to suit your CPU. Use `--download` with `archive.py` if you need to retrieve the archival releases from their official sources.

[Detailed replication instructions](bill_extension/REPLICATION.md)

## Repository guide

| Path | Purpose |
| --- | --- |
| [`bounds.py`](bounds.py) | Shortfall bounds, marginal allocation intervals and lot rounding |
| [`study.py`](study.py) | Historical and 2026 verification panels, sensitivity analysis and bootstrap |
| [`validate.py`](validate.py) | Independent linear-program and synthetic-book validation |
| [`bill_extension/archive.py`](bill_extension/archive.py) | Retrieval and extraction of historical Treasury bidder tables |
| [`bill_extension/analyze_bills.py`](bill_extension/analyze_bills.py) | Extended bill panel, coupon comparisons and estimates |
| [`bill_extension/robustness.py`](bill_extension/robustness.py) | Coverage thresholds, withdrawal curves, calendar checks and tenor comparisons |
| [`results/`](results/) | Underlying study estimates and numerical verification |
| [`bill_extension/results/`](bill_extension/results/) | Auction-level results, cohort summaries, robustness tables and audit records |
| [`bill_extension/archive_pdfs/`](bill_extension/archive_pdfs/) | Original Treasury archival releases |

## Data and validation

### Data sources

| Dataset | Coverage |
| --- | --- |
| [`early_auctions_raw.json`](bill_extension/early_auctions_raw.json) | May 2003–December 2008 bill auctions |
| [`early_bidder_tables.csv`](bill_extension/early_bidder_tables.csv) | 770 matched regular bill auctions recovered from archival PDFs |
| [`auctions_raw.json`](auctions_raw.json) | January 2009–November 2026 legacy Fiscal Data snapshot |
| [`auctions_2026_v2_raw.json`](auctions_2026_v2_raw.json) | October–November 2026 replacement Fiscal Data API snapshot |
| [`december_2026_raw.json`](bill_extension/december_2026_raw.json) | December 1–16, 2026 auctions |

Official sources are the U.S. Treasury Fiscal Data API and historical TreasuryDirect additional results releases. [Fiscal Data API documentation](https://fiscaldata.treasury.gov/api-documentation/) · [Historical Treasury auction releases](https://treasurydirect.gov/auctions/auction-previous-announcements-results/additional-results-press-releases/)

### Numerical validation

- 1.2 million synthetic auction books across continuous and rounded/capped scenarios.
- 37,416 independent linear-program endpoints reproduced in the bill panel.
- Integer-lot floor checks covering 307 selected proration rates and up to 200,000 lot sizes per rate.

[Simulation verification](results/verification.json) · [Bill panel data and numerical audit](bill_extension/results/audit.json)

### Research documentation

- [Original pre-analysis protocol](PROTOCOL.md)
- [Treasury bill extension design](bill_extension/DESIGN.md)
- [Additional robustness design](bill_extension/ROBUSTNESS_DESIGN.md)
- [Complete replication guide](bill_extension/REPLICATION.md)

---

<div align="center">
  <sub>DDH · Treasury auction microstructure research · TheNeuroneLab</sub>
</div>
