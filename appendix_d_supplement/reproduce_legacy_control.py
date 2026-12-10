"""Reproduce the Appendix D 26-week controlled forecast from the two Task A Parquets."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import duckdb


WEEK = timedelta(weeks=1)
TARGET = datetime(2022, 2, 1, 7)
CALENDAR = tuple(TARGET + k * WEEK for k in range(-56, 1))
LOOKBACK = 26


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc(origin):
    return origin.isoformat(timespec="seconds") + "Z"


def read_inputs(db, data_dir):
    cells = defaultdict(dict)
    # Task A has already frozen eligibility, the pre-cutoff covariates and the
    # complete half-open seven-day same-episode shipment label at each origin.
    rows = db.execute("""
        SELECT index_at_utc::TIMESTAMP, prior_order, highest_stage,
               CASE WHEN activity_recency_days <= 1 THEN 1
                    WHEN activity_recency_days <= 7 THEN 2
                    WHEN activity_recency_days <= 30 THEN 3 ELSE 4 END,
               CASE WHEN episode_age_days <= 7 THEN 1
                    WHEN episode_age_days <= 30 THEN 2
                    WHEN episode_age_days <= 90 THEN 3 ELSE 4 END,
               count(*), count_if(shipped_within_7d),
               count_if(followup_complete IS DISTINCT FROM TRUE
                        OR shipped_within_7d IS NULL OR prior_order IS NULL
                        OR highest_stage IS NULL OR highest_stage NOT BETWEEN 0 AND 5
                        OR activity_recency_days IS NULL OR episode_age_days IS NULL
                        OR activity_recency_days <= 0 OR activity_recency_days >= 60
                        OR episode_age_days < activity_recency_days)
        FROM read_parquet(?) GROUP BY 1,2,3,4,5
    """, [str(data_dir / "cohorts.parquet")]).fetchall()
    for origin, prior_order, stage, recency, age, n, shipments, invalid in rows:
        require(not invalid, f"Incomplete labels or invalid covariates at {origin}")
        cells[origin][prior_order, stage, recency, age] = n, shipments
    require(sorted(cells) == list(CALENDAR), "Unexpected cohort calendar")
    require(sum(n for day in cells.values() for n, _ in day.values()) == 16_334_183,
            "Unexpected number of Task A cohort rows")

    peaks = {}
    rows = db.execute("""
        SELECT time_bucket(INTERVAL '7 days', hour_start_at_utc::TIMESTAMP,
                           ?::TIMESTAMP) AS origin,
               max(distinct_pair_recipients), count(*), count(DISTINCT hour_start_at_utc),
               count_if(hour_complete IS DISTINCT FROM TRUE OR distinct_pair_recipients IS NULL
                        OR distinct_pair_recipients < 0
                        OR date_trunc('hour', hour_start_at_utc) <> hour_start_at_utc)
        FROM read_parquet(?)
        WHERE hour_start_at_utc >= ? AND hour_start_at_utc < ?
        GROUP BY 1
    """, [TARGET, str(data_dir / "promotion_hours.parquet"), CALENDAR[0], TARGET + WEEK]).fetchall()
    for origin, peak, n, distinct_hours, invalid in rows:
        require(n == distinct_hours == 168 and not invalid,
                f"Incomplete or duplicate promotion hours in the week of {origin}")
        peaks[origin] = peak
    require(sorted(peaks) == list(CALENDAR), "Unexpected promotion-hour calendar")
    return cells, peaks


def regress(donors, origin, benchmark, complement):
    # Center both predictors to solve the two slope normal equations with an intercept.
    time = [(date - origin) / WEEK for date in donors]
    mx = statistics.mean(time)
    mz = statistics.mean(benchmark[:-1])
    my = statistics.mean(complement[:-1])
    x = [v - mx for v in time]
    z = [v - mz for v in benchmark[:-1]]
    y = [v - my for v in complement[:-1]]

    def dot(a, b):
        return math.fsum(u * v for u, v in zip(a, b, strict=True))

    xx, zz, xz = dot(x, x), dot(z, z), dot(x, z)
    xy, zy = dot(x, y), dot(z, y)
    determinant = xx * zz - xz * xz
    require(determinant > 1e-12 * xx * zz, f"Singular donor regression at {origin}")
    time_slope = (xy * zz - zy * xz) / determinant
    benchmark_slope = (zy * xx - xy * xz) / determinant
    intercept = my - time_slope * mx - benchmark_slope * mz
    return intercept + benchmark_slope * benchmark[-1]


def forecast(origin, donors, cells):
    common = set(cells[origin]).intersection(*(cells[d] for d in donors))
    # Recency bin 2 starts strictly ABOVE one day, per the original closed-right edges.
    narrow = {cell for cell in common if cell[0] and cell[1] >= 4 and cell[2] >= 2}

    def rates(group):
        keys = sorted(group)
        n = sum(cells[origin][key][0] for key in keys)
        require(n > 0, f"Empty common-support group at {origin}")
        standardized = [
            100 * math.fsum(cells[origin][key][0] * (cells[d][key][1] / cells[d][key][0])
                            for key in keys) / n
            for d in [*donors, origin]
        ]
        return n, standardized

    comp_n, comp = rates(common - narrow)
    narrow_n, benchmark = rates(narrow)
    pred = regress(donors, origin, benchmark, comp)
    supported = comp_n + narrow_n
    n = sum(n for n, _ in cells[origin].values())
    share = comp_n / supported
    gap = comp[-1] - pred
    return {
        "origin_utc": utc(origin), "donors_utc": [utc(d) for d in donors],
        "total_episodes": n, "supported_episodes": supported, "support_fraction": supported / n,
        "complementary_episodes": comp_n, "narrow_episodes": narrow_n,
        "narrow_observed_pct": benchmark[-1], "complementary_observed_pct": comp[-1],
        "complementary_forecast_pct": pred, "complementary_gap_pp": gap,
        "recombined_observed_pct": share * comp[-1] + (1 - share) * benchmark[-1],
        "recombined_forecast_pct": share * pred + (1 - share) * benchmark[-1],
        "recombined_gap_pp": share * gap,
    }


def run(data_dir):
    with duckdb.connect(":memory:") as db:
        db.execute("SET TimeZone='UTC'")
        cells, peaks = read_inputs(db, data_dir)
    # Historical origins require a complete 26-slot history, then the realized
    # promotion screen at the origin, >=5 screened donors and >=95% coverage.
    # February 1 bypasses the origin promotion screen.
    folds = []
    for i in range(LOOKBACK, len(CALENDAR)):
        origin = CALENDAR[i]
        if origin != TARGET and peaks[origin] >= 1000:
            continue
        donors = [d for d in CALENDAR[i - LOOKBACK:i] if peaks[d] < 1000]
        if len(donors) < 5:
            continue
        row = forecast(origin, donors, cells)
        if row["support_fraction"] >= 0.95:
            folds.append(row)
    require(folds and folds[-1]["origin_utc"] == utc(TARGET), "Factual forecast unavailable")
    target = folds.pop()
    errors = [row["recombined_gap_pp"] for row in folds]
    require(errors, "No scored historical origins")
    rmse = math.sqrt(statistics.mean(e * e for e in errors))
    as_large = sum(abs(e) >= abs(target["recombined_gap_pp"]) for e in errors)

    # Reference values are checked AFTER the independent calculation.
    require(len(target["donors_utc"]) == 14 and len(folds) == 14, "Unexpected donor or fold count")
    require((target["total_episodes"], target["complementary_episodes"], target["narrow_episodes"])
            == (278485, 272939, 5486), "Factual support mismatch")
    for label, estimate, reference in (
        ("complementary gap", target["complementary_gap_pp"], -0.009039672257937226),
        ("recombined gap", target["recombined_gap_pp"], -0.008861557354437024),
        ("historical RMSE", rmse, 0.2680400828001942),
    ):
        require(math.isclose(estimate, reference, rel_tol=0, abs_tol=1e-10),
                f"{label} mismatch: {estimate} vs {reference}")
    require(as_large == 13, "Unexpected historical tail count")
    return {
        "method": "Legacy 26-week controlled model", "target": target,
        "historical_fold_count": len(folds), "historical_recombined_rmse_pp": rmse,
        "historical_abs_recombined_gaps_at_least_factual": as_large,
        "historical_folds": folds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/derived"),
                        help="directory containing cohorts.parquet and promotion_hours.parquet")
    parser.add_argument("--output", type=Path, help="write verified JSON here (default: stdout)")
    args = parser.parse_args()
    if args.output:
        inputs = {(args.data_dir / name).resolve() for name in ("cohorts.parquet", "promotion_hours.parquet")}
        require(args.output.resolve() not in inputs, "Output must be distinct from both input files")
    result = run(args.data_dir)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
