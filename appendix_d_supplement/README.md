# Appendix D supplemental reproduction

The legacy 26-week controlled model gives a February 1 complementary-group gap of **−0.009040 percentage points** and a recombined gap of **−0.008862 percentage points**. Common support covers 278,425 of 278,485 eligible episodes, including 5,486 in the narrow subgroup. The 14 scored historical origins have a recombined root mean square error of 0.268040 pp. Thirteen have an absolute gap at least as large as February 1's.

Run from the repository root after Task A has built its two Parquet files. The script was tested with Python 3.12.16 and DuckDB 2.0.1.

```sh
python appendix_d_supplement/reproduce_legacy_control.py --data-dir data/derived --output reproduced_legacy_control_26w.json
```

The command reads only `cohorts.parquet` and `promotion_hours.parquet`. It calculates the donor and held-out rosters from the hourly promotion counts. It exits with an error if input coverage, reference support counts, donor and fold counts, or the historical numeric checks fail. It writes JSON after these checks pass. The supplied `appendix_d_supplement/legacy_control_26w.json` records both group sizes, observed and forecast risks, and all donor dates for the factual forecast and each scored historical origin. Fields ending in `_pct` are percentages and fields ending in `_pp` are differences in percentage points.

Each fit searches the preceding 26 Tuesday slots at 07:00 UTC and requires at least five dates whose largest hourly distinct-pair promotion count in follow-up is below 1,000. Historical forecast origins must also pass that screen. Eligibility, prior order, highest pre-index stage, episode age, activity recency and same-episode seven-day shipments come from Task A's frozen cohorts. Internal age cut points (7, 30, 90 days) and recency cut points (1, 7, 30 days) are right-closed. The original narrow subgroup requires prior order, stage 4 or 5 and recency strictly greater than one day.

Only cells appearing at the origin and on every selected donor date contribute. The historical scoring rule requires at least 95% target coverage. Within each group, the forecast origin's episode counts determine the cell weights for all dates. The model regresses the complementary group's standardized shipment risk on an intercept, relative calendar week and the narrow group's same-date standardized risk, giving each donor date equal weight. Recombination uses the supported origin's group sizes and carries the observed narrow-group risk into both the observed and forecast pooled risks.
