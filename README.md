# Fingerhut promotion dispatch

Jingchun Zhang and Jiawen Tang studied Fingerhut’s February 1, 2022 promotion dispatch for their STATS 420 causal inference course project. The analysis compares seven-day shipment risk in the frozen dispatch cohort with a forecast standardized from earlier Tuesday cohorts. The observed risk exceeded the primary forecast by 0.06513 percentage points on 278,384 supported episodes. The calendar-level uncertainty leaves the causal effect unresolved.

## Reproduce the analysis

Obtain the original `export.csv` and `event-definitions.csv` from the course materials. Keep them on your machine. The build checks both files against the SHA-256 digests and byte counts in `audit/source_checksums.json`.

From the repository root, use [uv](https://docs.astral.sh/uv/) to run Python 3.12.16 with the pinned packages:

```sh
uv run --no-project --python 3.12.16 --with-requirements requirements.txt \
  python src/build_full.py --events "/path/to/export.csv" \
  --event-definitions "/path/to/event-definitions.csv"
```

The event log is 4.47 GB. The cohort builder uses a 5 GB DuckDB memory limit and temporary disk space in the checkout. The dependency installation may need network access. The pipeline writes local cohort files under `data/derived/`, a provenance manifest under `audit/`, analysis CSVs and the Appendix D model output under `results/`, and the generated forecast backtest PDF under `figures/`.

On macOS, check the five verified result CSVs:

```sh
shasum -a 256 -c audit/verified_results.sha256
```

## Code and results

- `src/build_cohorts.py` constructs UTC episodes and freezes eligible journeys before each index time.
- `src/estimate_primary.py` estimates the standardized historical forecast and runs forward backtests.
- `src/run_sensitivity.py` checks calendar lookback, fulfillment, recipient selection, and shipment timestamp conventions.
- `report/build_tables.py` generates the report’s numerical tables from the aggregate results.
- `appendix_d_supplement/` reproduces the separate 26-week legacy controlled model and documents its donor and backtest dates.
- `protocol/analysis.md` and `config/analysis.yml` specify the assumptions and settings. The pipeline generates the cohort manifest they reference.
