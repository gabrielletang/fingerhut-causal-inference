#!/usr/bin/env python3
"""Forecast seven-day shipment risks from Task A's frozen Tuesday cohorts.

Run from the repository root:
    uv run --with duckdb==2.0.1 --with pyyaml --with reportlab python src/estimate_primary.py
Use --figure-only to redraw Figure 2 from results/placebos.csv.

CSV risks are probabilities; gaps, errors, and RMSE are in percentage points.
Blank cells mean unavailable or inapplicable. Lists and cell audits are JSON.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

import duckdb
import yaml


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = "locked_primary"
SCREENED = "locked_retrospective"
LEGACY = "legacy_replication"
LABELS = {
    PRIMARY: "Locked primary historical benchmark",
    SCREENED: "Locked retrospective sensitivity",
    LEGACY: "Legacy replication",
}


class CellCount(NamedTuple):
    episodes: int
    shipments: int


def utc(value):
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def iso(value):
    return value.isoformat().replace("+00:00", "Z")


def json_cell(value):
    return json.dumps(value, separators=(",", ":"), default=iso)


def read_specification(root):
    config = yaml.safe_load((root / "config/analysis.yml").read_text())
    manifest = json.loads((root / config["task_b_input"]).read_text())
    source = config["sources"]["cohorts"]
    cohort_fields = manifest["outputs"][source["manifest_output"]]
    standardization = config["standardization"]
    calendar = config["calendar"]
    manifest_calendar = manifest["index_calendar"]
    start, end = (utc(calendar[key]) for key in ("first_index_at_utc", "last_index_at_utc"))
    horizon = timedelta(days=config["estimand"]["outcome"]["horizon_days"])
    indices = [
        start + i * timedelta(days=calendar["step_days"])
        for i in range(calendar["candidate_dates"])
    ]
    if (
        config["protocol_version"] != 1
        or manifest["schema_version"] != config["manifest_schema_version"]
        or manifest["timezone"] != calendar["timezone"] or calendar["timezone"] != "UTC"
        or list(cohort_fields["key"]) != source["key"]
        or not set(standardization["baseline_fields"]) <= set(cohort_fields["baseline_fields"])
        or standardization["baseline_fields"] != [
            "prior_order", "highest_stage", "episode_age_days", "activity_recency_days",
        ]
        or calendar["candidate_dates"] != manifest_calendar["indices"]
        or calendar["step_days"] != manifest_calendar["step_days"]
        or start != utc(manifest_calendar["first_index_at_utc"])
        or end != utc(manifest_calendar["last_index_at_utc"])
        or indices[-1] != end or end != utc(config["estimand"]["index_at_utc"])
        or any(index.weekday() != 1 or index.strftime("%H:%M:%S") != "07:00:00"
               for index in indices)
    ):
        raise ValueError("Locked configuration and cohort manifest do not agree")
    return config, manifest, indices, horizon


def sql_bin(field, edges, right_closed=False):
    operator = "<=" if right_closed else "<"
    tests = [f"WHEN {field} {operator} {edge:g} THEN {i}"
             for i, edge in enumerate(edges[1:]) if edge is not None]
    return f"CASE {' '.join(tests)} ELSE {len(edges) - 2} END"


def load_locked_cells(db, path, config, manifest, indices, horizon):
    """Aggregate outcomes by the four pre-index fields and validate the source."""
    standardization = config["standardization"]
    age = sql_bin("episode_age_days", standardization["bins"]["episode_age_days_edges"])
    recency = sql_bin(
        "activity_recency_days", standardization["bins"]["activity_recency_days_edges"],
    )
    stages = ", ".join(map(str, standardization["categorical_levels"]["highest_stage"]))
    recency_min, recency_max = standardization["baseline_validation"][
        "activity_recency_days_open_interval"
    ]
    age_min = standardization["baseline_validation"]["episode_age_days_exclusive_lower_bound"]
    cohort_audit = db.execute(f"""
        SELECT index_at_utc, prior_order, highest_stage, {age} AS age_bin,
               {recency} AS recency_bin, count(*) AS episodes,
               count(*) FILTER (WHERE shipped_within_7d) AS shipments,
               count(*) FILTER (WHERE issued_in_index_hour) AS issued,
               count(*) FILTER (WHERE followup_complete IS TRUE) AS complete,
               count(*) FILTER (WHERE shipped_within_7d IS NOT NULL) AS known,
               count(*) FILTER (WHERE NOT coalesce(
                   prior_order IS NOT NULL AND highest_stage IN ({stages})
                   AND isfinite(episode_age_days) AND episode_age_days > {age_min}
                   AND isfinite(activity_recency_days)
                   AND activity_recency_days > {recency_min}
                   AND activity_recency_days < {recency_max}
                   AND activity_recency_days <= episode_age_days
                   AND customer_id IS NOT NULL AND account_id IS NOT NULL
                   AND episode_start_at_utc <= last_activity_at_utc
                   AND last_activity_at_utc < index_at_utc
                   AND last_activity_at_utc > index_at_utc - INTERVAL 60 DAY,
                   false
               )) AS invalid_baseline,
               count(*) FILTER (WHERE
                   followup_complete IS NULL
                   OR followup_complete IS DISTINCT FROM (shipped_within_7d IS NOT NULL)
                   OR (shipped_within_7d IS TRUE AND shipment_at_utc IS NULL)
                   OR (shipped_within_7d IS FALSE AND shipment_at_utc IS NOT NULL)
                   OR (shipment_at_utc IS NOT NULL AND (
                       shipment_at_utc < index_at_utc
                       OR shipment_at_utc >= index_at_utc + ?::INTERVAL
                   ))
               ) AS invalid_label
        FROM read_parquet(?)
        GROUP BY 1, 2, 3, 4, 5
        ORDER BY 1, 2, 3, 4, 5
    """, [horizon, str(path)]).fetchall()
    cells = {index: {} for index in indices}
    totals = {index: Counter() for index in indices}
    coverage_end = utc(manifest["source_coverage"]["observed_through_at_utc"])
    for row in cohort_audit:
        index, prior, stage, age_bin, recency_bin, n, ships, issued, complete, known, bad_x, bad_y = row
        if index not in cells or bad_x or bad_y:
            raise ValueError(
                f"Unexpected cutoff or invalid frozen data at {index}: "
                f"{bad_x} baseline rows, {bad_y} label rows"
            )
        if index + horizon > coverage_end and complete:
            raise ValueError(f"Complete outcome flags beyond manifest coverage at {index}")
        cells[index][(prior, stage, age_bin, recency_bin)] = CellCount(n, ships)
        totals[index].update(
            episodes=n, shipments=ships, issued=issued, complete=complete, known=known,
        )
    counts = {utc(row["index_at_utc"]): row for row in manifest["denominators_by_index"]}
    for index, total in totals.items():
        expected = counts[index]
        total["matches_manifest"] = (
            total["episodes"] == expected["eligible_episodes"]
            and total["issued"] == expected["issued_episodes"]
            and total["shipments"] == expected["shipped_episodes"]
            and total["known"] == total["episodes"] - expected["shipment_unknown_episodes"]
            and (total["episodes"] == total["complete"]) == expected["followup_complete"]
        )
    factual = totals[indices[-1]]
    for name, field in (
        ("eligible_episodes", "episodes"), ("issued_episodes", "issued"),
        ("shipped_episodes", "shipments"),
    ):
        if config["estimand"]["target_checkpoints"][name] != manifest["february_1_checkpoints"]["observed"][name]:
            raise ValueError(f"February checkpoint disagrees between configuration and manifest: {name}")
        if factual[field] != config["estimand"]["target_checkpoints"][name]:
            raise ValueError(f"Frozen February cohort differs from the locked {name} checkpoint")
    return cells, totals


def classify_hours(db, path, indices, horizon, rules):
    """Classify windows only after checking all expected UTC hour starts."""
    expected = rules["complete_hours_required"]
    threshold = rules["exclude_when_any_hour_count_gte"]
    if horizon != timedelta(hours=expected):
        raise ValueError("Promotion window length disagrees with the shipment horizon")
    findings = db.execute("""
        WITH calendar AS (SELECT unnest(?::TIMESTAMPTZ[]) AS cutoff)
        SELECT cutoff, count(hour_start_at_utc) AS records,
               count(DISTINCT hour_start_at_utc) AS unique_hours,
               count(*) FILTER (
                   WHERE hour_start_at_utc = date_trunc('hour', hour_start_at_utc)
                     AND hour_complete IS TRUE AND distinct_pair_recipients >= 0
               ) AS valid_hours,
               max(distinct_pair_recipients) AS peak_pairs,
               list(hour_start_at_utc ORDER BY hour_start_at_utc)
                   FILTER (WHERE distinct_pair_recipients >= ?) AS large_hours
        FROM calendar
        LEFT JOIN read_parquet(?)
             ON hour_start_at_utc >= cutoff AND hour_start_at_utc < cutoff + ?::INTERVAL
        GROUP BY cutoff
        ORDER BY cutoff
    """, [indices, threshold, str(path), horizon]).fetchall()
    return {
        cutoff: {
            "hour_screen_status": (
                "unclassifiable_hours" if (records, unique, valid) != (expected,) * 3
                else "realized_high_volume" if large else "clear"
            ),
            "hour_records": records,
            "hour_unique_starts": unique,
            "hour_valid_records": valid,
            "hour_peak_distinct_pair_recipients": peak,
            "high_volume_hour_starts_utc": large or [],
        }
        for cutoff, records, unique, valid, peak, large in findings
    }


def equal_date_model(config):
    support = config["standardization"]["support"]
    minimum_episodes = support["minimum_episodes_per_cell_per_training_date"]
    minimum_dates = support["minimum_qualifying_dates_per_cell"]

    def fit(origin, cell, donors, cells):
        qualifying = [
            (date, cells[date][cell]) for date in donors
            if cell in cells[date] and cells[date][cell].episodes >= minimum_episodes
        ]
        if len(qualifying) < minimum_dates:
            return qualifying, None, None
        weight = 1 / len(qualifying)
        weights = [weight] * len(qualifying)
        risk = math.fsum(
            w * counts.shipments / counts.episodes
            for w, (_, counts) in zip(weights, qualifying)
        )
        return qualifying, risk, weights

    return fit


def donor_window(origin, indices, totals, hours, horizon, weeks, screened):
    nominal = [origin - timedelta(weeks=lag) for lag in range(weeks, 0, -1)]
    excluded = {}
    donors = []
    for date in nominal:
        if date not in indices:
            reason = "outside_manifest_calendar"
        elif not totals[date]["episodes"]:
            reason = "missing_or_empty_cohort"
        elif totals[date]["complete"] != totals[date]["episodes"]:
            reason = "incomplete_donor_followup"
        elif date + horizon > origin:
            reason = "donor_outcome_not_mature_at_cutoff"
        elif screened and hours[date]["hour_screen_status"] != "clear":
            reason = hours[date]["hour_screen_status"]
        else:
            donors.append(date)
            continue
        excluded[iso(date)] = reason
    return nominal, donors, excluded


def standardize(row, target_cells, donors, cells, fit):
    target_date = row["index_at_utc"]
    donor_cells = {date: cells[date] for date in donors}
    supported_episodes = supported_shipments = 0
    details = []
    for cell, (n, shipments) in target_cells.items():
        contributing, risk, weights = fit(target_date, cell, donors, donor_cells)
        if weights is not None and not math.isclose(
            math.fsum(weights), 1.0, rel_tol=0, abs_tol=1e-12,
        ):
            raise ValueError(f"Donor weights do not sum to one at {target_date}, {cell}")
        if any(date not in donors for date, _ in contributing):
            raise ValueError(f"Cell uses a donor outside the vetted donor window: {target_date}")
        if risk is not None:
            if row["method"] != LEGACY and not 0 <= risk <= 1:
                raise ValueError(f"Cell prediction is outside [0, 1]: {target_date}, {cell}")
            supported_episodes += n
            supported_shipments += shipments
        details.append({
            "cell": cell, "target_episodes": n, "target_shipments": (
                shipments if row["target_followup_complete"] else None
            ),
            "risk": risk, "contributing_dates": [
                [iso(date), count.episodes, count.shipments]
                for date, count in contributing
            ],
            "donor_weight_sum": math.fsum(weights) if weights is not None else None,
            "donor_weights": weights,
        })
    if not supported_episodes:
        row["status"] = "no_supported_target_cells"

    total = row["target_episodes"]
    excluded = total - supported_episodes
    mass = excluded / total
    predicted_denom = sum(detail["target_episodes"] for detail in details if detail["risk"] is not None)
    if predicted_denom != supported_episodes or sum(detail["target_episodes"] for detail in details) != total:
        raise ValueError(f"Target support or total denominator mismatch: {target_date}")
    for detail in details:
        detail["target_weight"] = (
            detail["target_episodes"] / predicted_denom if detail["risk"] is not None else 0.0
        )
    weight_sum = math.fsum(detail["target_weight"] for detail in details)
    if supported_episodes and not math.isclose(weight_sum, 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Target weights do not sum to one: {target_date}")

    known = row["target_followup_complete"]
    observed = supported_shipments / supported_episodes if supported_episodes and known else None
    predicted = math.fsum(
        detail["target_weight"] * detail["risk"]
        for detail in details if detail["risk"] is not None
    ) if supported_episodes else None
    if observed is not None and supported_episodes != predicted_denom:
        raise ValueError(f"Observed and forecast denominators differ: {target_date}")
    predicted_lower = (1 - mass) * predicted if predicted is not None else 0.0
    predicted_upper = predicted_lower + mass
    full_observed = row["full_observed_risk"]
    excluded_shipments = row["full_observed_shipments"] - supported_shipments if known else None
    row.update(
        supported_episodes=supported_episodes,
        supported_observed_denominator=supported_episodes if known else None,
        supported_predicted_denominator=predicted_denom,
        supported_observed_shipments=supported_shipments if known else None,
        supported_observed_risk=observed,
        supported_predicted_risk=predicted,
        signed_error_pp=100 * (observed - predicted) if observed is not None else None,
        excluded_episodes=excluded,
        excluded_fraction=mass,
        excluded_observed_shipments=excluded_shipments,
        excluded_observed_risk=excluded_shipments / excluded if excluded and known else None,
        full_predicted_risk_lower=predicted_lower,
        full_predicted_risk_upper=predicted_upper,
        full_gap_lower_pp=100 * (full_observed - predicted_upper) if known else None,
        full_gap_upper_pp=100 * (full_observed - predicted_lower) if known else None,
        observed_predicted_denominators_match=(
            row["target_followup_complete"] and supported_episodes == predicted_denom
        ),
        target_cell_weight_sum=weight_sum,
        cell_audit=details,
    )


def make_folds(
    method, indices, totals, hours, horizon, weeks, minimum_donors, cells, fit,
    minimum_support_fraction=0,
):
    folds = []
    for origin in indices:
        factual = origin == indices[-1]
        screened = method != PRIMARY
        nominal, donors, excluded = donor_window(
            origin, indices, totals, hours, horizon, weeks, screened,
        )
        if any(date >= origin or date + horizon > origin for date in donors):
            raise ValueError(f"Future outcome reached the training set: {origin}")
        full_calendar = nominal[0] >= indices[0]
        total = totals[origin]
        n = total["episodes"]
        complete = n > 0 and total["complete"] == total["known"] == n
        screen_status = hours[origin]["hour_screen_status"]
        reason = (
            "missing_or_empty_target_cohort" if not n
            else screen_status if screened and not factual and screen_status != "clear"
            else "insufficient_usable_training_dates" if len(donors) < minimum_donors
            else ""
        )
        row = {
            "method": method,
            "analysis_label": LABELS[method],
            "index_at_utc": origin,
            "role": "factual" if factual else "placebo",
            "status": reason,
            "target_episodes": n,
            "target_followup_complete": complete,
            "target_followup_end_at_utc": origin + horizon,
            "manifest_counts_match": bool(total["matches_manifest"]),
            "full_observed_shipments": total["shipments"] if complete else None,
            "full_observed_risk": total["shipments"] / n if complete else None,
            "full_calendar_lookback": full_calendar,
            "nominal_lookback_slots": weeks,
            "minimum_usable_training_dates": minimum_donors,
            "minimum_target_support_fraction": minimum_support_fraction,
            "calendar_slots_available": sum(date in indices for date in nominal),
            "first_nominal_slot_at_utc": nominal[0],
            "last_nominal_slot_at_utc": nominal[-1],
            "training_date_count": len(donors),
            "training_dates_utc": donors,
            "excluded_donor_slots": excluded,
            "latest_training_followup_end_at_utc": donors[-1] + horizon if donors else None,
            "no_future_training_labels": all(date + horizon <= origin for date in donors),
            "retrospective_donor_screen_applied": screened,
            "retrospective_target_screen_applied": screened and not factual,
            **hours[origin],
        }
        if not reason:
            standardize(row, cells[origin], donors, cells, fit)
            if not row["status"] and 1 - row["excluded_fraction"] < minimum_support_fraction:
                row["status"] = "below_minimum_target_support"
                row["signed_error_pp"] = None
            if not row["status"]:
                row["status"] = "factual" if factual else "scored" if complete else "incomplete_target_followup"
        row["scored"] = row["status"] == "scored"
        row["calibration_eligible"] = row["scored"] and full_calendar
        row["calibration_exclusion"] = (
            "factual_target" if factual else row["status"] if not row["scored"]
            else "" if full_calendar else "incomplete_calendar_lookback"
        )
        folds.append(row)
    return folds


def type7(sorted_values, probability):
    index = (len(sorted_values) - 1) * probability
    lower, upper = math.floor(index), math.ceil(index)
    return sorted_values[lower] + (index - lower) * (sorted_values[upper] - sorted_values[lower])


def add_calibration(folds, settings):
    for row in folds:
        cutoff = row["index_at_utc"]
        dates = [
            prior for prior in folds
            if prior["calibration_eligible"] and prior["index_at_utc"] < cutoff
            and prior["target_followup_end_at_utc"] <= cutoff
        ]
        row.update(
            calibration_dates=len(dates),
            minimum_calibration_dates=settings["min_calibration_dates"],
            first_calibration_date_at_utc=dates[0]["index_at_utc"] if dates else None,
            last_calibration_date_at_utc=dates[-1]["index_at_utc"] if dates else None,
        )
        predicted = row.get("supported_predicted_risk")
        if predicted is None or row["status"] == "below_minimum_target_support":
            row["interval_status"] = "no_supported_forecast"
            continue
        if len(dates) < settings["min_calibration_dates"]:
            row["interval_status"] = "insufficient_calibration_dates"
            continue
        errors = sorted(date["signed_error_pp"] for date in dates)
        error_lo, error_hi = [type7(errors, q) for q in settings["quantiles"]]
        risk_lo, risk_hi = [min(1, max(0, predicted + e / 100)) for e in (error_lo, error_hi)]
        mass = row["excluded_fraction"]
        full_lo, full_hi = (1 - mass) * risk_lo, (1 - mass) * risk_hi + mass
        p, p_supported = row["full_observed_risk"], row["supported_observed_risk"]
        row.update(
            interval_status="available",
            calibration_error_lower_pp=error_lo,
            calibration_error_upper_pp=error_hi,
            supported_risk_interval_lower=risk_lo,
            supported_risk_interval_upper=risk_hi,
            supported_gap_interval_lower_pp=100 * (p_supported - risk_hi) if p_supported is not None else None,
            supported_gap_interval_upper_pp=100 * (p_supported - risk_lo) if p_supported is not None else None,
            full_risk_interval_lower=full_lo,
            full_risk_interval_upper=full_hi,
            full_gap_interval_lower_pp=100 * (p - full_hi) if p is not None else None,
            full_gap_interval_upper_pp=100 * (p - full_lo) if p is not None else None,
        )


def error_summary(rows, factual_gap, prefix):
    result = {prefix + "_dates": len(rows)}
    if rows:
        key = lambda row: row["signed_error_pp"]
        minimum, maximum = min(rows, key=key), max(rows, key=key)
        result.update({
            prefix + "_first_date_at_utc": rows[0]["index_at_utc"],
            prefix + "_last_date_at_utc": rows[-1]["index_at_utc"],
            prefix + "_rmse_pp": math.sqrt(math.fsum(key(row) ** 2 for row in rows) / len(rows)),
            prefix + "_signed_min_pp": key(minimum),
            prefix + "_signed_min_at_utc": minimum["index_at_utc"],
            prefix + "_signed_max_pp": key(maximum),
            prefix + "_signed_max_at_utc": maximum["index_at_utc"],
            prefix + "_absolute_tail_ge_factual_count": (
                sum(abs(key(row)) >= abs(factual_gap) for row in rows)
                if factual_gap is not None else None
            ),
        })
    return result


def pair_locked_folds(primary, screened):
    for original, sensitivity in zip(primary, screened, strict=True):
        if original["index_at_utc"] != sensitivity["index_at_utc"]:
            raise ValueError("Paired folds are misaligned")
        paired = original["scored"] and sensitivity["scored"]
        original["paired_locked_scored_date"] = sensitivity["paired_locked_scored_date"] = paired
        if paired:
            sensitivity["paired_primary_signed_error_pp"] = original["signed_error_pp"]
            sensitivity["screened_minus_primary_signed_error_pp"] = (
                sensitivity["signed_error_pp"] - original["signed_error_pp"]
            )


def summarize(folds):
    factual = {k: v for k, v in folds[-1].items() if k != "cell_audit"}
    placebo = [row for row in folds if row["role"] == "placebo"]
    scored = [row for row in placebo if row["scored"]]
    gap = factual.get("signed_error_pp")
    factual.update(
        historical_candidate_dates=len(placebo),
        unscored_placebo_dates=len(placebo) - len(scored),
        unscored_reasons=dict(Counter(row["status"] for row in placebo if not row["scored"])),
        scored_but_ineligible_for_calibration_dates=sum(not row["calibration_eligible"] for row in scored),
        all_folds_no_future_training_labels=all(row["no_future_training_labels"] for row in folds),
        dates_matching_manifest_counts=sum(row["manifest_counts_match"] for row in folds),
        **error_summary(scored, gap, "scored"),
        **error_summary([row for row in scored if row["calibration_eligible"]], gap, "calibration_eligible"),
    )
    if factual["method"] in (PRIMARY, SCREENED):
        factual.update(error_summary(
            [row for row in scored if row["paired_locked_scored_date"]], gap, "paired_scored",
        ))
    return factual


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: iso(value) if isinstance(value, datetime)
                else json_cell(value) if isinstance(value, (list, dict))
                else value
                for key, value in row.items()
            })


def compare_legacy_reference(folds, source):
    """Keep the earlier audit's values and reconstructed deltas side by side."""
    count_fields = {
        "target_episodes": "eligible_episodes",
        "supported_episodes": "episodes_on_common_support",
        "training_date_count": "eligible_training_weeks",
    }
    metric_fields = {
        "supported_observed_risk": ("observed_ship_risk_percent", 100),
        "supported_predicted_risk": ("predicted_ship_risk_percent", 100),
        "signed_error_pp": ("observed_minus_predicted_pp", 1),
    }
    tolerance_pp = 1e-10
    references = {}
    with source.open(newline="", encoding="utf-8") as stream:
        for entry in csv.DictReader(stream):
            cutoff = utc(entry["index_date_utc_0700"] + "T07:00:00Z")
            if cutoff in references:
                raise ValueError(f"Duplicate legacy reference cutoff: {cutoff}")
            references[cutoff] = entry

    reference_placebos = []
    for row in folds:
        cutoff = row["index_at_utc"]
        entry = references.pop(cutoff, None)
        row["legacy_reference_present"] = entry is not None
        evaluated = row["scored"] or row["status"] == "factual"
        row["legacy_reference_roster_match"] = evaluated == (entry is not None)
        if entry is None:
            continue
        if int(entry["dispatch_week"]) != (row["role"] == "factual"):
            raise ValueError(f"Legacy reference target role disagrees at {cutoff}")
        exact = evaluated
        for name, key in count_fields.items():
            expected = int(entry[key])
            estimate = row.get(name) if evaluated else None
            row["legacy_reference_" + name] = expected
            row["legacy_delta_" + name] = estimate - expected if estimate is not None else None
            exact &= estimate == expected
        for name, (key, scale) in metric_fields.items():
            expected = float(entry[key])
            estimate = row.get(name) if evaluated else None
            delta = estimate * scale - expected if estimate is not None else None
            suffix = name + ("_percent" if scale == 100 else "")
            row["legacy_reference_" + suffix] = expected
            row["legacy_delta_" + suffix] = delta
            exact &= delta is not None and abs(delta) <= tolerance_pp
        row["legacy_reference_numeric_match"] = exact
        if row["role"] == "placebo":
            reference_placebos.append({
                "index_at_utc": cutoff,
                "signed_error_pp": row["legacy_reference_signed_error_pp"],
            })
    if references:
        raise ValueError(f"Legacy reference includes cutoffs outside the calendar: {list(references)}")

    factual = folds[-1]
    factual.update(
        legacy_reference_roster_mismatches=sum(not row["legacy_reference_roster_match"] for row in folds),
        legacy_reference_matched_result_rows=sum(row.get("legacy_reference_numeric_match", False) for row in folds),
        legacy_reference_compared_result_rows=sum(row["legacy_reference_present"] for row in folds),
        legacy_reference_tolerance_pp=tolerance_pp,
        **error_summary(
            reference_placebos, factual["legacy_reference_signed_error_pp"], "legacy_reference_scored",
        ),
    )


def estimate_locked(db, root, config, manifest, indices, horizon):
    sources = config["sources"]
    rules = config["comparison_dates"]
    rolling = rules["rolling_training"]
    cells, totals = load_locked_cells(
        db, root / sources["cohorts"]["manifest_output"], config, manifest, indices, horizon,
    )
    hours = classify_hours(
        db, root / sources["promotion_hours"]["manifest_output"], indices, horizon,
        rules["retrospective"],
    )
    fit = equal_date_model(config)
    locked = [
        make_folds(
            method, indices, totals, hours, horizon, rolling["lookback_weeks"],
            rolling["minimum_usable_training_dates"], cells, fit,
        )
        for method in (PRIMARY, SCREENED)
    ]
    for folds in locked:
        for row in folds:
            row["estimator"] = "Equal mean of qualifying date-specific cell risks"
            row["baseline_fields"] = config["standardization"]["baseline_fields"]
            row["baseline_bins"] = config["standardization"]["bins"]
            row["support_rule"] = "At least 20 episodes per cell-date and at least four contributing dates"
    pair_locked_folds(*locked)
    return locked, totals, hours


LEGACY_AGE_EDGES = (0, 7, 30, 90, None)
LEGACY_RECENCY_EDGES = (0, 1, 7, 30, 60)


def fit_legacy_cell(origin, cell, donor_dates, cells_by_date):
    """Evaluate an unclipped date-level OLS trend on strict common support."""
    contributors = [
        (date, cells_by_date[date][cell]) for date in donor_dates
        if cell in cells_by_date[date]
    ]
    if len(contributors) != len(donor_dates):
        return contributors, None, None

    # Extrapolating an unweighted OLS fit to week zero is a weighted sum
    # of the input risks. The same weights apply to every common-support cell.
    times = [(date - origin) / timedelta(weeks=1) for date, _ in contributors]
    time_mean = math.fsum(times) / len(times)
    centered_time = [time - time_mean for time in times]
    sum_squares = math.fsum(value ** 2 for value in centered_time)
    weights = [
        1 / len(times) - time_mean * value / sum_squares
        for value in centered_time
    ]
    risk = math.fsum(
        weight * count.shipments / count.episodes
        for weight, (_, count) in zip(weights, contributors)
    )
    return contributors, risk, weights


def estimate_legacy(db, root, config, indices, totals, hours, horizon):
    """Reconstruct the earlier audit from the derived data before reading its CSV."""
    age = sql_bin("episode_age_days", LEGACY_AGE_EDGES, right_closed=True)
    recency = sql_bin("activity_recency_days", LEGACY_RECENCY_EDGES, right_closed=True)
    path = root / config["sources"]["cohorts"]["manifest_output"]
    cells = defaultdict(dict)
    for date, prior, stage, age_bin, recency_bin, n, ships in db.execute(f"""
        SELECT index_at_utc, prior_order, highest_stage, {age}, {recency},
               count(*), count(*) FILTER (WHERE shipped_within_7d)
        FROM read_parquet(?)
        GROUP BY 1, 2, 3, 4, 5
        ORDER BY 1, 2, 3, 4, 5
    """, [str(path)]).fetchall():
        cells[date][(prior, stage, age_bin, recency_bin)] = CellCount(n, ships)

    folds = make_folds(
        LEGACY, indices, totals, hours, horizon, weeks=12, minimum_donors=4,
        cells=cells, fit=fit_legacy_cell, minimum_support_fraction=0.95,
    )
    for row in folds:
        row.update(
            estimator="Unweighted linear extrapolation over dates standardized to strict common support",
            baseline_fields=config["standardization"]["baseline_fields"],
            baseline_bins={
                "interval_closure": "right_closed_at_internal_edges",
                "episode_age_days_edges": list(LEGACY_AGE_EDGES),
                "activity_recency_days_edges": list(LEGACY_RECENCY_EDGES),
            },
            support_rule="Cell present on every usable donor date and at least 95% target coverage",
        )
    compare_legacy_reference(folds, root / "dispatch-forecast-backtest.csv")
    return folds


def render_backtest_figure(fold_path, figure_path):
    """Render Figure 2 solely from the saved fold table."""
    from datetime import date

    from reportlab.lib.colors import HexColor, white
    from reportlab.pdfgen.canvas import Canvas

    methods = (
        ("locked_primary", "Locked primary historical benchmark", "#12696D", "#E5F2F1"),
        ("locked_retrospective", "Locked retrospective sensitivity", "#30589A", "#E8EFF9"),
        ("legacy_replication", "Legacy replication", "#664F83", "#F0ECF6"),
    )
    folds = {method: {} for method, *_ in methods}
    factual = {}

    def number(row, field):
        raw = row.get(field)
        if raw in (None, ""):
            return None
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"Invalid figure field {field}: {raw}")
        return value

    def flag(row, field):
        raw = row[field].strip().lower()
        if raw not in {"true", "false", "1", "0"}:
            raise ValueError(f"Invalid figure field {field}: {raw}")
        return raw in {"true", "1"}

    with Path(fold_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method not in folds:
                continue
            origin = date.fromisoformat(row["index_at_utc"][:10])
            if row["role"] == "factual":
                if method in factual:
                    raise ValueError(f"Duplicate factual figure row for {method}")
                factual[method] = (origin, row)
            elif row["role"] == "placebo":
                if origin in folds[method]:
                    raise ValueError(f"Duplicate figure row for {method} on {origin}")
                folds[method][origin] = row
            else:
                raise ValueError(f"Unknown figure row role: {row['role']}")

    if set(factual) != set(folds):
        raise ValueError("The fold table must include a factual row for each method")
    target_dates = {origin for origin, _ in factual.values()}
    if len(target_dates) != 1:
        raise ValueError("The factual figure rows must share a target date")
    target_date = target_dates.pop()
    first_date = min(origin for method_folds in folds.values() for origin in method_folds)
    series = {}
    bands = {}
    gaps = {}
    for method in folds:
        method_errors = {}
        for origin, row in sorted(folds[method].items()):
            scored = flag(row, "scored")
            eligible = flag(row, "calibration_eligible")
            if eligible and not scored:
                raise ValueError(f"Unscored calibration figure row for {method} on {origin}")
            if scored:
                error = number(row, "signed_error_pp")
                if error is None:
                    raise ValueError(f"Missing scored error for {method} on {origin}")
                method_errors[origin] = (error, eligible)
        series[method] = method_errors
        _, target = factual[method]
        gaps[method] = number(target, "signed_error_pp")
        lower = number(target, "calibration_error_lower_pp")
        upper = number(target, "calibration_error_upper_pp")
        if lower is not None and upper is not None:
            if lower > upper:
                raise ValueError(f"Reversed calibration quantiles for {method}")
            bands[method] = (lower, upper)

    observed_values = [
        error for errors in series.values() for error, _ in errors.values()
    ]
    observed_values.extend(gap for gap in gaps.values() if gap is not None)
    observed_values.extend(endpoint for band in bands.values() for endpoint in band)
    low = min([-.10, *observed_values])
    high = max([.10, *observed_values])
    desired_step = (high - low) / 5
    scale = 10 ** math.floor(math.log10(desired_step))
    step = next(scale * multiplier for multiplier in (1, 2, 2.5, 5, 10)
                if scale * multiplier >= desired_step)
    tick_low = math.floor(low / step)
    tick_high = math.ceil(high / step)
    ticks = [i * step for i in range(tick_low, tick_high + 1)]
    low = ticks[0] - step * .16
    high = ticks[-1] + step * .16

    primary = series["locked_primary"]
    screened = series["locked_retrospective"]
    common = sorted(primary.keys() & screened.keys())

    width, height = 832, 598
    left, right = 98, 742
    elapsed_days = (target_date - first_date).days
    if elapsed_days <= 0:
        raise ValueError("Figure requires historical cutoffs before the factual date")

    def xpos(origin):
        return left + (right - left) * (origin - first_date).days / elapsed_days

    def rmse(values):
        return math.sqrt(math.fsum(value * value for value in values) / len(values))

    navy = HexColor("#152840")
    muted = HexColor("#4B6074")
    grid = HexColor("#DEE6ED")
    dispatch = HexColor("#B44123")
    label_x = 43

    output = Path(figure_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(output), pagesize=(width, height), invariant=1)
    pdf.setTitle("Figure 2. Seven-day shipment forecast backtest")
    pdf.setSubject("Supported shipment-risk forecast errors across Tuesday cohorts")
    pdf.setCreator("Task B forecast")

    def label(content, x, y, size, color=navy, font="Helvetica", align="left"):
        pdf.setFont(font, size)
        pdf.setFillColor(color)
        draw = {
            "left": pdf.drawString,
            "right": pdf.drawRightString,
            "center": pdf.drawCentredString,
        }[align]
        draw(x, y, content)

    def diamond(x, y, radius):
        shape = pdf.beginPath()
        shape.moveTo(x, y + radius)
        shape.lineTo(x + radius, y)
        shape.lineTo(x, y - radius)
        shape.lineTo(x - radius, y)
        shape.close()
        pdf.setFillColor(dispatch)
        pdf.drawPath(shape, stroke=0, fill=1)

    def dot(x, y, color, filled, radius=3.3):
        pdf.setFillColor(color if filled else white)
        pdf.setStrokeColor(color)
        pdf.setLineWidth(1)
        pdf.circle(x, y, radius, fill=1, stroke=1)

    label("FIGURE 2", label_x, 557, 9, muted, "Helvetica-Bold")
    label("Seven-day shipment forecast backtest", label_x, 528, 26, navy, "Helvetica-Bold")
    label(
        "Observed minus predicted shipment risk among supported target episodes (percentage points)",
        label_x, 507, 10.5, muted,
    )

    legend_y = 480
    dot(label_x + 4, legend_y + 3.1, navy, True)
    label("Calibration-eligible placebo", label_x + 15, legend_y, 9.5, muted)
    dot(199, legend_y + 3.1, navy, False)
    label("Scored placebo only", 210, legend_y, 9.5, muted)
    diamond(323, legend_y + 3.1, 4)
    label(f"{target_date:%b} {target_date.day} factual gap", 334, legend_y, 9.5, muted)
    if bands:
        pdf.setFillColor(HexColor("#E1E9F1"))
        pdf.rect(450, legend_y - 1, 14, 8, stroke=0, fill=1)
        label("Calibration error quantiles", 471, legend_y, 9.5, muted)

    month_ticks = [first_date]
    for year in range(first_date.year, target_date.year + 1):
        for month in (1, 3, 5, 7, 9, 11):
            month_start = date(year, month, 1)
            if (month_start - first_date).days >= 22 and (target_date - month_start).days >= 22:
                month_ticks.append(month_start)

    for (method, title, color_hex, band_hex), title_y in zip(methods, (451, 322, 193)):
        color = HexColor(color_hex)
        bottom, top = title_y - 108, title_y - 12
        method_errors = series[method]

        def ypos(error):
            return bottom + (top - bottom) * (error - low) / (high - low)

        label(title, label_x, title_y, 13, color, "Helvetica-Bold")
        scored_count = len(method_errors)
        eligible_count = sum(eligible for _, eligible in method_errors.values())
        summary = f"{scored_count} scored   /   {eligible_count} calibration-eligible"
        if scored_count:
            summary += f"   /   RMSE {rmse([error for error, _ in method_errors.values()]):.3f} pp"
        label(summary, width - label_x, title_y + 1, 9.5, muted, align="right")

        pdf.setFillColor(HexColor("#FCF0EA"))
        pdf.rect(right - 8, bottom, 16, top - bottom, stroke=0, fill=1)
        if method in bands:
            lower, upper = bands[method]
            pdf.setFillColor(HexColor(band_hex))
            pdf.rect(left, ypos(lower), right - left - 8, ypos(upper) - ypos(lower), stroke=0, fill=1)

        pdf.setStrokeColor(grid)
        pdf.setLineWidth(.55)
        for month in month_ticks:
            x = xpos(month)
            pdf.line(x, bottom, x, top)
        for tick in ticks:
            y = ypos(tick)
            pdf.setStrokeColor(HexColor("#8294A4") if tick == 0 else grid)
            pdf.setLineWidth(.8 if tick == 0 else .55)
            pdf.line(left, y, right, y)
            tick_label = f"{tick:+.3f}".rstrip("0").rstrip(".") if tick else "0"
            label(tick_label, left - 8, y - 2.8, 8.5, muted, align="right")

        for origin, (error, eligible) in method_errors.items():
            dot(xpos(origin), ypos(error), color, eligible)
        gap = gaps[method]
        if gap is not None:
            gap_y = ypos(gap)
            diamond(right, gap_y, 5.5)
            label(f"{gap:+.3f} pp", right + 10, gap_y - 3, 10, dispatch, "Helvetica-Bold")
        if not method_errors:
            label("No scored placebo forecasts", (left + right) / 2, top - 15, 9.5,
                  muted, align="center")

    year_format = "%b '%y"
    for month in month_ticks:
        label(month.strftime(year_format), xpos(month), 68, 9, muted, align="center")
    label(f"{target_date:%b} {target_date.day}", right, 68, 9, dispatch, "Helvetica-Bold", "center")

    pdf.setStrokeColor(grid)
    pdf.setLineWidth(.7)
    pdf.line(label_x, 54, width - label_x, 54)
    if common:
        primary_rmse = rmse([primary[origin][0] for origin in common])
        screened_rmse = rmse([screened[origin][0] for origin in common])
        label(
            f"RMSE on {len(common)} common scored dates   "
            f"Primary {primary_rmse:.3f} pp   /   Retrospective {screened_rmse:.3f} pp",
            label_x, 35, 10, navy, "Helvetica-Bold",
        )
    else:
        label("The two locked forecasts have no common scored dates.", label_x, 35, 10,
              navy, "Helvetica-Bold")
    band_note = (
        "  Shading shows the 2.5th and 97.5th percentiles of February 1 calibration errors."
        if bands else ""
    )
    label(f"Blank dates have no scored placebo error.{band_note}", label_x, 19, 9, muted)
    pdf.showPage()
    pdf.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--figure-only", action="store_true",
        help="Recreate the backtest PDF from the saved fold CSV.",
    )
    args = parser.parse_args()
    folds_path = ROOT / "results/placebos.csv"
    figure_path = ROOT / "figures/fig2_backtest.pdf"
    if not args.figure_only:
        config, manifest, indices, horizon = read_specification(ROOT)
        with duckdb.connect(config={"threads": 4}) as db:
            db.execute("SET TimeZone = 'UTC'")
            locked, totals, hours = estimate_locked(db, ROOT, config, manifest, indices, horizon)
            legacy = estimate_legacy(db, ROOT, config, indices, totals, hours, horizon)
        methods = [*locked, legacy]
        summaries = []
        transport = (
            "Causal interpretation requires the historical forecast to represent "
            "February 1 cancellation with routine targeting in supported cells."
        )
        for folds in methods:
            add_calibration(folds, config["calendar_prediction_uncertainty"])
            summary = summarize(folds)
            summary["causal_transport_assumption"] = transport if summary["method"] != LEGACY else None
            summary["verified_hour_records_all_candidate_windows"] = sum(
                window["hour_valid_records"] for window in hours.values()
                if window["hour_screen_status"] != "unclassifiable_hours"
            )
            summaries.append(summary)
        write_csv(ROOT / "results/primary.csv", summaries)
        write_csv(folds_path, [row for folds in methods for row in folds])
    render_backtest_figure(folds_path, figure_path)


if __name__ == "__main__":
    main()
