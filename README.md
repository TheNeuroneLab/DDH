# DDH

Replication package for the Treasury bill dealer dependence study, including the underlying nominal coupon analysis.

## Reproduction

Use Python 3.15.2, then install the analysis and PDF parsing dependencies:

```powershell
python -m pip install -r requirements.txt
```

Follow the [replication instructions](bill_extension/REPLICATION.md) for the historical and verification panels, independent numerical validation, archival bill extraction, and robustness analysis. The saved Treasury data, archival releases, and analysis outputs support offline reproduction.

The [original protocol](PROTOCOL.md), [bill study design](bill_extension/DESIGN.md), and [robustness design](bill_extension/ROBUSTNESS_DESIGN.md) describe the methods.
