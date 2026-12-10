"""Locked pre-dispatch demand calculations from the original full event log."""

from datetime import timedelta
from fractions import Fraction
from statistics import mean

from build_cohorts import rows, sql_in


def manifest_value(manifest, path):
    value = manifest
    for key in path:
        value = value[key]
    return value


def demand_rows(db, manifest, config, donor_dates, target):
    """Summarize B's seven-day windows using A's UTC-normalized raw_events view."""
    donor_dates = sorted(donor_dates)
    dates = [*donor_dates, target]
    window = timedelta(days=7)
    if not donor_dates or any(later - earlier < window for earlier, later in zip(dates, dates[1:])):
        raise ValueError("Expected earlier weekly donor cutoffs and a final demand target.")

    shopping = manifest_value(manifest, config["shopping_events_manifest_path"])
    order = manifest_value(manifest, config["order_events_manifest_path"])
    cutoffs = ", ".join("(CAST(? AS TIMESTAMP))" for _ in dates)
    counts = rows(db, f"""
        WITH cutoffs(index_at_utc) AS (VALUES {cutoffs}),
        bundles AS (
            SELECT index_at_utc, customer_id, account_id, event_at,
                   bool_or(event_name IN {sql_in(shopping)}) AS shopping,
                   bool_or(event_name IN {sql_in(order)}) AS ordered
            FROM raw_events
            JOIN cutoffs
              ON event_at >= index_at_utc - INTERVAL 7 DAY
             AND event_at < index_at_utc
            WHERE event_at >= ?::TIMESTAMP AND event_at < ?::TIMESTAMP
            GROUP BY index_at_utc, customer_id, account_id, event_at
        ),
        pairs AS (
            SELECT index_at_utc, customer_id, account_id,
                   count(*) FILTER (WHERE shopping) AS shopping_bundles,
                   count(*) FILTER (WHERE ordered) AS order_bundles
            FROM bundles
            GROUP BY index_at_utc, customer_id, account_id
        )
        SELECT index_at_utc, count(*) AS active_pairs,
               sum(shopping_bundles) AS shopping_bundles,
               sum(order_bundles) AS order_bundles
        FROM pairs
        GROUP BY index_at_utc
        ORDER BY index_at_utc
    """, [*dates, dates[0] - window, target])
    if len(counts) != len(dates):
        raise ValueError("A required pre-dispatch demand window has no active pairs.")

    multiplier = config["rate_multiplier"]
    output = []
    for metric in ["shopping", "order"]:
        raw_counts = [row[f"{metric}_bundles"] for row in counts]
        rates = [
            Fraction(multiplier * count, row["active_pairs"])
            for count, row in zip(raw_counts, counts)
        ]
        for row, count, rate in zip(counts, raw_counts, rates):
            is_target = row is counts[-1]
            result = {
                "section": "pre_dispatch_demand",
                "metric": metric,
                "index_at_utc": row["index_at_utc"],
                "window_start_at_utc": row["index_at_utc"] - window,
                "role": "target" if is_target else "reference",
                "bundle_count": count,
                "active_pairs": row["active_pairs"],
                "bundles_per_1000_active_pairs": float(rate),
            }
            if is_target:
                result.update({
                    "reference_date_count": len(donor_dates),
                    "reference_mean_bundle_count": mean(raw_counts[:-1]),
                    "reference_mean_bundles_per_1000_active_pairs": float(mean(rates[:-1])),
                    "count_rank_low": 1 + sum(value < count for value in raw_counts),
                    "count_rank_high": sum(value <= count for value in raw_counts),
                    "rate_rank_low": 1 + sum(value < rate for value in rates),
                    "rate_rank_high": sum(value <= rate for value in rates),
                })
            output.append(result)
    return output
