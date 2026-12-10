#!/usr/bin/env python3
"""Build frozen Tuesday risk sets and full-log promotion counts from the Fingerhut CSVs."""

import argparse
import csv
import hashlib
import json
import platform
import shlex
import tempfile
from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb


TARGET = date(2022, 2, 1)
CHECKPOINTS = {"eligible_episodes": 278485, "issued_episodes": 230993, "shipped_episodes": 1958}
EVENT_HEADER = (
    "customer_id", "account_id", "ed_id", "event_name", "event_timestamp",
    "journey_steps_until_end",
)
STAGES = {
    0: ("Other activity", ()),
    1: ("Browsing or application", (
        "browse_products", "add_to_cart", "view_cart", "begin_checkout",
        "application_web_submit", "application_web_view", "application_web_pending",
        "application_web_declined", "application_phone_pending", "application_phone_declined",
    )),
    2: ("Credit approval", ("application_web_approved", "application_phone_approved")),
    3: ("Order placed", ("place_order_web", "place_order_phone")),
    4: ("Account activation", ("account_activitation",)),
    5: ("Downpayment", (
        "account_downpaymentreceived", "account_downpaymentcleared",
        "place_downpayment", "place_downpayment_phone",
    )),
}
SHOPPING = ("browse_products", "add_to_cart", "view_cart", "begin_checkout")
CATALOG = ("catalog_(mail)", "catalog_(email)_(experian)", "catalog_mail", "catalog_email_experian")
KEY = ("index_at_utc", "customer_id", "account_id", "episode_start_at_utc")
COHORT_PATH = Path("data/derived/cohorts.parquet")
PROMOTION_PATH = Path("data/derived/promotion_hours.parquet")
TABLE_PATH = Path("results/table1_cohort.csv")
MANIFEST_PATH = Path("audit/cohort_manifest.json")
BASELINE_TIMESTAMPS = (
    "episode_start_at_utc", "last_activity_at_utc", "first_order_at_utc",
    "last_order_at_utc", "last_promotion_at_utc", "last_shopping_at_utc",
    "last_catalog_contact_at_utc",
)
COHORT_FIELDS = {
    "index_at_utc": "Tuesday 07:00 UTC cutoff.",
    "customer_id": "Customer ID from the raw log.",
    "account_id": "Account ID from the raw log.",
    "episode_start_at_utc": "First observed timestamp in this episode. Together with customer_id and account_id, identifies an episode.",
    "last_activity_at_utc": "Latest event of any type in this episode strictly before the cutoff. Upper bound on every baseline input timestamp.",
    "prior_order": "Whether a web or phone order was recorded in this episode before the cutoff.",
    "first_order_at_utc": "Earliest pre-cutoff web or phone order in this episode, or null.",
    "last_order_at_utc": "Latest pre-cutoff web or phone order in this episode, or null.",
    "highest_stage": "Highest recorded pre-cutoff stage code in this episode. See stage_codes.",
    "episode_age_days": "Elapsed time from episode start to cutoff, divided by 86,400 seconds.",
    "activity_recency_days": "Elapsed time from last pre-cutoff activity to cutoff, divided by 86,400 seconds.",
    "prior_promotion_count": "Distinct pre-cutoff promotion timestamps in this episode.",
    "last_promotion_at_utc": "Latest pre-cutoff promotion timestamp in this episode, or null.",
    "prior_promotion_count_7d": "Distinct promotion timestamps in this episode in [cutoff - 7 days, cutoff).",
    "prior_shopping_count": "Distinct pre-cutoff timestamps with any shopping event in this episode.",
    "last_shopping_at_utc": "Latest pre-cutoff shopping timestamp in this episode, or null.",
    "prior_shopping_count_7d": "Distinct shopping timestamps in this episode in [cutoff - 7 days, cutoff).",
    "prior_catalog_contact_count": "Distinct pre-cutoff timestamps with catalog mail or email contact in this episode.",
    "last_catalog_contact_at_utc": "Latest pre-cutoff catalog contact in this episode, or null.",
    "issued_in_index_hour": "Same-episode promotion in [cutoff, cutoff + 1 hour). Null when the hour is incomplete.",
    "first_index_hour_promotion_at_utc": "First observed same-episode promotion in the index hour, or null.",
    "index_hour_complete": "Whether extract coverage reaches the end of the index hour.",
    "shipped_within_7d": "Same-episode shipment in [cutoff, cutoff + 7 days). Null when the seven-day window is incomplete.",
    "shipment_at_utc": "Observed same-episode shipment timestamp within the seven-day window, or null.",
    "followup_complete": "Whether extract coverage reaches cutoff + 7 days.",
    "observed_same_episode_activity_7d": "Whether the observed portion of the seven-day window contains any same-episode event.",
}
PROMOTION_FIELDS = {
    "hour_start_at_utc": "Start of UTC hour. Includes hours with zero observed promotions.",
    "promotion_event_rows": "Raw promotion_created records in the hour, including duplicates.",
    "distinct_customer_recipients": "Unique customer IDs with at least one promotion_created record in the hour.",
    "distinct_pair_recipients": "Unique customer-account pairs with at least one promotion_created record in the hour.",
    "hour_complete": "Whether the full hour lies within the extract's observed timestamp range.",
}


def sql_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def sql_in(names):
    return "(" + ", ".join(map(sql_literal, names)) + ")"


def rows(db, query, parameters=None):
    result = db.execute(query, parameters)
    columns = [entry[0] for entry in result.description]
    return [dict(zip(columns, values)) for values in result.fetchall()]


def source_file(path):
    before = path.stat()
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed while hashing: {path}")
    return {"path": str(path), "bytes": after.st_size, "sha256": checksum}, after.st_mtime_ns


def source_definitions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {int(row["event_definition_id"]): row["event_name"] for row in csv.DictReader(stream)}


def fmt_utc(value):
    if isinstance(value, datetime):
        return value.isoformat().replace("+00:00", "") + "Z"
    raise TypeError(f"{value!r} is not a datetime")


def ingest(db, events, scratch):
    with events.open(encoding="utf-8-sig", newline="") as stream:
        if tuple(next(csv.reader(stream))) != EVENT_HEADER:
            raise ValueError(f"Unexpected event CSV header in {events}")

    raw = sql_literal(scratch / "raw.parquet")
    print("Reading and typing the full event export", flush=True)
    db.execute(f"""
        COPY (
            SELECT customer_id, account_id, ed_id, event_name,
                   event_timestamp::TIMESTAMP AS event_at
            FROM read_csv(?, header = true, auto_detect = false, columns = {{
                'customer_id': 'BIGINT', 'account_id': 'BIGINT', 'ed_id': 'INTEGER',
                'event_name': 'VARCHAR', 'event_timestamp': 'TIMESTAMPTZ',
                'journey_steps_until_end': 'BIGINT'
            }})
        ) TO {raw} (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [str(events)])
    db.execute(f"CREATE VIEW raw_events AS SELECT * FROM read_parquet({raw})")
    stats = rows(db, """
        SELECT count(*) AS event_rows, min(event_at) AS observed_start_at_utc,
               max(event_at) AS observed_through_at_utc,
               count(*) FILTER (WHERE customer_id IS NULL OR account_id IS NULL
                   OR event_at IS NULL OR event_name IS NULL OR event_name = '') AS invalid_event_rows,
               count(*) FILTER (WHERE event_name = 'order_shipped') AS shipment_event_rows,
               count(*) FILTER (WHERE event_name = 'order_shipped'
                   AND event_at = date_trunc('day', event_at)) AS shipment_rows_at_midnight_utc
        FROM raw_events
    """)[0]
    if not stats["event_rows"] or stats["invalid_event_rows"]:
        raise ValueError(f"Empty export or invalid event rows: {stats}")
    return stats


def make_calendar(db, start, end, first_index, last_index):
    last_cutoff = datetime.combine(last_index, time(7))
    first_with_lookback = start + timedelta(days=60)
    if first_index is None:
        first_cutoff = last_cutoff - timedelta(weeks=(last_cutoff - first_with_lookback).days // 7)
    else:
        first_cutoff = datetime.combine(first_index, time(7))
    if not first_with_lookback <= first_cutoff <= last_cutoff <= end:
        raise ValueError("Index range must lie in source coverage with at least 60 days of initial history.")

    db.execute("""
        CREATE TEMP TABLE bounds AS
        SELECT ?::TIMESTAMP AS first_cutoff, ?::TIMESTAMP AS last_cutoff,
               ?::TIMESTAMP AS observed_start, ?::TIMESTAMP AS observed_through
    """, [first_cutoff, last_cutoff, start, end])
    db.execute("""
        CREATE TEMP TABLE index_calendar AS
        SELECT index_at_utc,
               index_at_utc + INTERVAL 1 HOUR <= observed_through AS index_hour_complete,
               index_at_utc + INTERVAL 7 DAY <= observed_through AS followup_complete
        FROM bounds, range(first_cutoff, last_cutoff + INTERVAL 7 DAY, INTERVAL 7 DAY) t(index_at_utc)
    """)
    return first_cutoff, last_cutoff


def build_promotion_hours(db):
    db.execute("""
        CREATE TEMP TABLE promotion_hours AS
        WITH counts AS (
            SELECT date_trunc('hour', event_at) AS hour_start_at_utc,
                   count(*) AS promotion_event_rows,
                   count(DISTINCT customer_id) AS distinct_customer_recipients,
                   count(DISTINCT (customer_id, account_id)) AS distinct_pair_recipients
            FROM raw_events
            WHERE event_name = 'promotion_created'
            GROUP BY 1
        )
        SELECT hour_start_at_utc, coalesce(promotion_event_rows, 0) AS promotion_event_rows,
               coalesce(distinct_customer_recipients, 0) AS distinct_customer_recipients,
               coalesce(distinct_pair_recipients, 0) AS distinct_pair_recipients,
               hour_start_at_utc >= observed_start AND
                   hour_start_at_utc + INTERVAL 1 HOUR <= observed_through AS hour_complete
        FROM bounds,
             range(date_trunc('hour', observed_start),
                   date_trunc('hour', observed_through) + INTERVAL 1 HOUR,
                   INTERVAL 1 HOUR) h(hour_start_at_utc)
        LEFT JOIN counts USING (hour_start_at_utc)
    """)


def build_episode_weeks(db):
    stage_case = " ".join(
        f"WHEN event_name IN {sql_in(names)} THEN {code}"
        for code, (_, names) in STAGES.items() if names
    )
    print("Reconstructing customer–account episodes and weekly event history", flush=True)
    db.execute(f"""
        CREATE TABLE visit_times AS
        SELECT customer_id, account_id, event_at,
               bool_or(event_name = 'order_shipped') AS ship,
               bool_or(event_name = 'promotion_created') AS promo,
               bool_or(event_name IN {sql_in(STAGES[3][1])}) AS placed_order,
               bool_or(event_name IN {sql_in(SHOPPING)}) AS shopping,
               bool_or(event_name IN {sql_in(CATALOG)}) AS catalog_contact,
               max(CASE {stage_case} ELSE 0 END)::UTINYINT AS stage
        FROM raw_events, bounds
        WHERE event_at < last_cutoff + INTERVAL 7 DAY
        GROUP BY customer_id, account_id, event_at
    """)
    db.execute("""
        CREATE TABLE episode_weeks AS
        WITH previous AS (
            SELECT *, lag(event_at) OVER pair_time AS previous_at,
                      lag(ship) OVER pair_time AS previous_shipped
            FROM visit_times
            WINDOW pair_time AS (PARTITION BY customer_id, account_id ORDER BY event_at)
        ),
        episodes AS (
            SELECT * EXCLUDE (previous_at, previous_shipped),
                   max(CASE WHEN previous_at IS NULL OR previous_shipped
                            OR event_at >= previous_at + INTERVAL 60 DAY
                            THEN event_at END)
                       OVER (PARTITION BY customer_id, account_id ORDER BY event_at
                             ROWS UNBOUNDED PRECEDING) AS episode_start_at_utc
            FROM previous
        ),
        indexed AS (
            SELECT *, time_bucket(INTERVAL 7 DAY, event_at, last_cutoff) AS week_start
            FROM episodes, bounds
        )
        SELECT customer_id, account_id, episode_start_at_utc, week_start,
               max(event_at) AS last_activity_at_utc, max(stage) AS week_stage,
               min(event_at) FILTER (WHERE placed_order) AS week_first_order,
               max(event_at) FILTER (WHERE placed_order) AS week_last_order,
               count(*) FILTER (WHERE promo) AS week_promotions,
               max(event_at) FILTER (WHERE promo) AS week_last_promotion,
               count(*) FILTER (WHERE shopping) AS week_shopping,
               max(event_at) FILTER (WHERE shopping) AS week_last_shopping,
               count(*) FILTER (WHERE catalog_contact) AS week_catalog,
               max(event_at) FILTER (WHERE catalog_contact) AS week_last_catalog,
               min(event_at) FILTER (WHERE promo AND event_at < week_start + INTERVAL 1 HOUR)
                   AS first_hour_promotion,
               min(event_at) FILTER (WHERE ship) AS week_shipment,
               count(*) FILTER (WHERE ship) AS shipment_timestamps
        FROM indexed
        GROUP BY customer_id, account_id, episode_start_at_utc, week_start
    """)


def build_cohort_rows(db):
    print("Freezing baseline snapshots and attaching same-episode outcomes", flush=True)
    db.execute("""
        CREATE TABLE cohort_rows AS
        WITH cumulative AS (
            SELECT *, lead(week_start) OVER (episode ORDER BY week_start) AS next_week,
                   max(week_stage) OVER prefix AS highest_stage,
                   min(week_first_order) OVER prefix AS first_order_at_utc,
                   max(week_last_order) OVER prefix AS last_order_at_utc,
                   sum(week_promotions) OVER prefix AS prior_promotion_count,
                   max(week_last_promotion) OVER prefix AS last_promotion_at_utc,
                   sum(week_shopping) OVER prefix AS prior_shopping_count,
                   max(week_last_shopping) OVER prefix AS last_shopping_at_utc,
                   sum(week_catalog) OVER prefix AS prior_catalog_contact_count,
                   max(week_last_catalog) OVER prefix AS last_catalog_contact_at_utc
            FROM episode_weeks, bounds
            WHERE week_start < last_cutoff
            WINDOW episode AS (PARTITION BY customer_id, account_id, episode_start_at_utc),
                   prefix AS (episode ORDER BY week_start ROWS UNBOUNDED PRECEDING)
        ),
        frozen AS (
            SELECT *,
                   unnest(range(
                       greatest(week_start + INTERVAL 7 DAY, first_cutoff),
                       least(next_week + INTERVAL 7 DAY, last_cutoff + INTERVAL 7 DAY,
                             last_activity_at_utc + INTERVAL 60 DAY),
                       INTERVAL 7 DAY
                   )) AS index_at_utc
            FROM cumulative
            WHERE week_shipment IS NULL
        )
        SELECT b.index_at_utc, b.customer_id, b.account_id, b.episode_start_at_utc,
               b.last_activity_at_utc, b.first_order_at_utc IS NOT NULL AS prior_order,
               b.first_order_at_utc, b.last_order_at_utc, b.highest_stage,
               epoch(b.index_at_utc - b.episode_start_at_utc) / 86400 AS episode_age_days,
               epoch(b.index_at_utc - b.last_activity_at_utc) / 86400 AS activity_recency_days,
               b.prior_promotion_count::BIGINT AS prior_promotion_count, b.last_promotion_at_utc,
               CASE WHEN b.week_start + INTERVAL 7 DAY = b.index_at_utc
                   THEN b.week_promotions ELSE 0 END AS prior_promotion_count_7d,
               b.prior_shopping_count::BIGINT AS prior_shopping_count, b.last_shopping_at_utc,
               CASE WHEN b.week_start + INTERVAL 7 DAY = b.index_at_utc
                   THEN b.week_shopping ELSE 0 END AS prior_shopping_count_7d,
               b.prior_catalog_contact_count::BIGINT AS prior_catalog_contact_count,
               b.last_catalog_contact_at_utc,
               CASE WHEN i.index_hour_complete THEN f.first_hour_promotion IS NOT NULL END
                   AS issued_in_index_hour,
               f.first_hour_promotion AS first_index_hour_promotion_at_utc, i.index_hour_complete,
               CASE WHEN i.followup_complete THEN f.week_shipment IS NOT NULL END AS shipped_within_7d,
               f.week_shipment AS shipment_at_utc, i.followup_complete,
               f.week_start IS NOT NULL AS observed_same_episode_activity_7d
        FROM frozen b
        JOIN index_calendar i USING (index_at_utc)
        LEFT JOIN episode_weeks f
            ON f.customer_id = b.customer_id AND f.account_id = b.account_id
            AND f.episode_start_at_utc = b.episode_start_at_utc AND f.week_start = b.index_at_utc
    """)


def validate(db):
    print("Checking eligibility, timestamps, follow-up, and denominator reconciliation", flush=True)
    checks = {}
    checks["duplicate_cohort_keys"] = db.execute(f"""
        SELECT count(*) FROM (
            SELECT {", ".join(KEY)} FROM cohort_rows GROUP BY ALL HAVING count(*) > 1
        )
    """).fetchone()[0]
    checks["multiple_open_episodes_per_index_and_pair"] = db.execute("""
        SELECT count(*) FROM (
            SELECT index_at_utc, customer_id, account_id
            FROM cohort_rows GROUP BY ALL HAVING count(*) > 1
        )
    """).fetchone()[0]
    checks["baseline_leakage_or_invalid_recency_rows"] = db.execute(f"""
        SELECT count(*) FROM cohort_rows
        WHERE greatest({", ".join(BASELINE_TIMESTAMPS)}) >= index_at_utc
           OR greatest({", ".join(BASELINE_TIMESTAMPS)}) > last_activity_at_utc
           OR last_activity_at_utc <= index_at_utc - INTERVAL 60 DAY
           OR episode_start_at_utc > last_activity_at_utc
           OR prior_order <> (first_order_at_utc IS NOT NULL)
           OR (first_order_at_utc IS NULL) <> (last_order_at_utc IS NULL)
           OR first_order_at_utc > last_order_at_utc OR highest_stage NOT BETWEEN 0 AND 5
           OR (prior_promotion_count = 0) <> (last_promotion_at_utc IS NULL)
           OR (prior_shopping_count = 0) <> (last_shopping_at_utc IS NULL)
           OR (prior_catalog_contact_count = 0) <> (last_catalog_contact_at_utc IS NULL)
           OR prior_promotion_count_7d > prior_promotion_count
           OR prior_shopping_count_7d > prior_shopping_count
           OR (prior_promotion_count_7d > 0) <>
                coalesce(last_promotion_at_utc >= index_at_utc - INTERVAL 7 DAY, false)
           OR (prior_shopping_count_7d > 0) <>
                coalesce(last_shopping_at_utc >= index_at_utc - INTERVAL 7 DAY, false)
    """).fetchone()[0]
    checks["pre_index_shipment_in_eligible_episode_rows"] = db.execute("""
        SELECT count(*) FROM cohort_rows c JOIN episode_weeks w
            USING (customer_id, account_id, episode_start_at_utc)
        WHERE w.week_shipment < c.index_at_utc
    """).fetchone()[0]
    checks["invalid_followup_or_index_hour_rows"] = db.execute("""
        SELECT count(*) FROM cohort_rows
        WHERE index_hour_complete <> (issued_in_index_hour IS NOT NULL)
           OR followup_complete <> (shipped_within_7d IS NOT NULL)
           OR (index_hour_complete AND issued_in_index_hour <>
               (first_index_hour_promotion_at_utc IS NOT NULL))
           OR (followup_complete AND shipped_within_7d <> (shipment_at_utc IS NOT NULL))
           OR shipment_at_utc < index_at_utc OR shipment_at_utc >= index_at_utc + INTERVAL 7 DAY
           OR first_index_hour_promotion_at_utc < index_at_utc
           OR first_index_hour_promotion_at_utc >= index_at_utc + INTERVAL 1 HOUR
           OR (NOT observed_same_episode_activity_7d AND
               (shipment_at_utc IS NOT NULL OR first_index_hour_promotion_at_utc IS NOT NULL))
    """).fetchone()[0]
    checks["promotion_hour_count_violations"] = db.execute("""
        SELECT count(*) FROM promotion_hours
        WHERE distinct_customer_recipients > distinct_pair_recipients
           OR distinct_pair_recipients > promotion_event_rows
    """).fetchone()[0]
    checks["promotion_row_reconciliation_difference"] = db.execute("""
        SELECT (SELECT count(*) FROM raw_events WHERE event_name = 'promotion_created')
               - (SELECT sum(promotion_event_rows) FROM promotion_hours)
    """).fetchone()[0]

    summary = rows(db, """
        SELECT i.index_at_utc, i.index_hour_complete, i.followup_complete,
               count(c.customer_id) AS eligible_episodes,
               count(*) FILTER (WHERE issued_in_index_hour) AS issued_episodes,
               count(*) FILTER (WHERE NOT issued_in_index_hour) AS unissued_episodes,
               count(*) FILTER (WHERE c.customer_id IS NOT NULL AND issued_in_index_hour IS NULL)
                   AS issuance_unknown_episodes,
               count(*) FILTER (WHERE shipped_within_7d) AS shipped_episodes,
               count(*) FILTER (WHERE NOT shipped_within_7d) AS unshipped_episodes,
               count(*) FILTER (WHERE c.customer_id IS NOT NULL AND shipped_within_7d IS NULL)
                   AS shipment_unknown_episodes,
               count(*) FILTER (WHERE NOT observed_same_episode_activity_7d)
                   AS episodes_without_observed_same_episode_activity_7d
        FROM index_calendar i LEFT JOIN cohort_rows c USING (index_at_utc)
        GROUP BY ALL ORDER BY i.index_at_utc
    """)
    checks["indices_with_denominator_mismatch"] = sum(
        r["eligible_episodes"] != r["issued_episodes"] + r["unissued_episodes"] + r["issuance_unknown_episodes"]
        or r["eligible_episodes"] != r["shipped_episodes"] + r["unshipped_episodes"] + r["shipment_unknown_episodes"]
        or (r["followup_complete"] and r["shipment_unknown_episodes"] != 0)
        or (r["index_hour_complete"] and r["issuance_unknown_episodes"] != 0)
        for r in summary
    )
    if any(checks.values()):
        raise ValueError(f"Cohort validation failed: {checks}")
    return checks, summary


def make_table1(db, cutoff):
    return rows(db, """
        WITH strata(stratum, order_id, grouped_prior_order) AS (
            VALUES ('All eligible', 1, NULL), ('Prior order', 2, true), ('No prior order', 3, false)
        ),
        counts AS (
            SELECT prior_order AS grouped_prior_order, count(*) AS eligible_episodes,
                   count(issued_in_index_hour) AS issuance_known_episodes,
                   count(*) FILTER (WHERE issued_in_index_hour) AS issued_episodes,
                   count(shipped_within_7d) AS shipment_known_episodes,
                   count(*) FILTER (WHERE shipped_within_7d) AS shipped_episodes,
                   count(*) FILTER (WHERE NOT observed_same_episode_activity_7d)
                       AS episodes_without_observed_same_episode_activity_7d
            FROM cohort_rows
            WHERE index_at_utc = ?
            GROUP BY GROUPING SETS ((), (prior_order))
        )
        SELECT ?::TIMESTAMP AS index_at_utc, stratum,
               coalesce(eligible_episodes, 0) AS eligible_episodes,
               coalesce(issuance_known_episodes, 0) AS issuance_known_episodes,
               coalesce(issued_episodes, 0) AS issued_episodes,
               coalesce(eligible_episodes - issuance_known_episodes, 0) AS issuance_unknown_episodes,
               100.0 * issued_episodes / nullif(issuance_known_episodes, 0) AS issuance_percent,
               coalesce(shipment_known_episodes, 0) AS shipment_known_episodes,
               coalesce(shipped_episodes, 0) AS shipped_episodes,
               coalesce(eligible_episodes - shipment_known_episodes, 0) AS shipment_unknown_episodes,
               100.0 * shipped_episodes / nullif(shipment_known_episodes, 0) AS shipment_percent,
               coalesce(episodes_without_observed_same_episode_activity_7d, 0)
                   AS episodes_without_observed_same_episode_activity_7d
        FROM strata s LEFT JOIN counts c
            ON s.grouped_prior_order IS NOT DISTINCT FROM c.grouped_prior_order
        ORDER BY order_id
    """, [cutoff, cutoff])


def checkpoint_report(db, summary):
    cutoff = datetime.combine(TARGET, time(7))
    target = next((r for r in summary if r["index_at_utc"] == cutoff), None)
    if target is None:
        return {"index_at_utc": cutoff, "status": "index outside requested range", "expected": CHECKPOINTS}
    actual = {key: target[key] for key in CHECKPOINTS}
    deltas = {key: actual[key] - CHECKPOINTS[key] for key in CHECKPOINTS}
    full_hour = rows(db, "SELECT * FROM promotion_hours WHERE hour_start_at_utc = ?", [cutoff])[0]
    pair_matches = rows(db, """
        WITH source_pairs AS (
            SELECT customer_id, account_id
            FROM raw_events
            WHERE event_name = 'promotion_created'
                AND event_at >= ? AND event_at < ?::TIMESTAMP + INTERVAL 1 HOUR
            GROUP BY ALL
        ),
        pair_last_event AS (
            SELECT customer_id, account_id, max(event_at) AS last_event
            FROM raw_events GROUP BY ALL
        )
        SELECT count(DISTINCT c.customer_id) AS eligible_customers,
               count(*) FILTER (WHERE p.customer_id IS NOT NULL) AS eligible_pairs_issued_in_any_episode,
               count(*) FILTER (WHERE p.customer_id IS NOT NULL AND c.issued_in_index_hour = false)
                   AS eligible_pairs_issued_only_in_another_episode,
               count(*) FILTER (WHERE a.last_event < c.index_at_utc)
                   AS eligible_pairs_with_no_subsequent_event_in_export,
               count(*) FILTER (WHERE c.issued_in_index_hour AND c.shipped_within_7d)
                   AS issued_and_shipped_episodes
        FROM cohort_rows c
        LEFT JOIN source_pairs p USING (customer_id, account_id)
        JOIN pair_last_event a USING (customer_id, account_id)
        WHERE c.index_at_utc = ?
    """, [cutoff, cutoff, cutoff])[0]
    return {
        "index_at_utc": cutoff, "expected": CHECKPOINTS, "observed": actual, "difference": deltas,
        "status": "matches all three checkpoints" if not any(deltas.values()) else "differs from checkpoints",
        "full_log_index_hour": full_hour, **pair_matches,
        "definition_note": (
            "Pair-level matching can also attach an index-hour promotion from a new episode. "
            "The cohort counts only promotions in the eligible episode."
        ),
    }


def dictionary_audit(db, definitions):
    raw = rows(db, """
        SELECT ed_id, event_name, count(*) AS event_rows
        FROM raw_events GROUP BY ALL ORDER BY ed_id, event_name
    """)
    observed_ids = {event["ed_id"] for event in raw}
    return {
        "raw_event_types": raw,
        "raw_types_with_missing_definition": [event for event in raw if event["ed_id"] not in definitions],
        "raw_types_with_different_definition_name": [
            {**event, "definition_name": definitions[event["ed_id"]]}
            for event in raw
            if event["ed_id"] in definitions and event["event_name"] != definitions[event["ed_id"]]
        ],
        "definitions_without_raw_id": {k: v for k, v in definitions.items() if k not in observed_ids},
    }


def export_parquet(db, table, destination, timestamps, order):
    destination.parent.mkdir(parents=True, exist_ok=True)
    replacement = ", ".join(f"{name}::TIMESTAMPTZ AS {name}" for name in timestamps)
    db.execute(f"""
        COPY (
            SELECT * REPLACE ({replacement}) FROM {table} ORDER BY {", ".join(order)}
        ) TO {sql_literal(destination)} (FORMAT PARQUET, COMPRESSION ZSTD)
    """)


def write_outputs(db, output_root, scratch, table1, manifest):
    export_parquet(db, "cohort_rows", scratch / COHORT_PATH,
                   (*BASELINE_TIMESTAMPS, "index_at_utc", "first_index_hour_promotion_at_utc",
                    "shipment_at_utc"), KEY)
    export_parquet(db, "promotion_hours", scratch / PROMOTION_PATH,
                   ("hour_start_at_utc",), ("hour_start_at_utc",))
    (scratch / TABLE_PATH).parent.mkdir(parents=True, exist_ok=True)
    with (scratch / TABLE_PATH).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table1[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows({**r, "index_at_utc": fmt_utc(r["index_at_utc"])} for r in table1)
    (scratch / MANIFEST_PATH).parent.mkdir(parents=True, exist_ok=True)
    (scratch / MANIFEST_PATH).write_text(
        json.dumps(manifest, indent=2, default=fmt_utc) + "\n", encoding="utf-8",
    )
    for output in (COHORT_PATH, PROMOTION_PATH, TABLE_PATH, MANIFEST_PATH):
        destination = output_root / output
        destination.parent.mkdir(parents=True, exist_ok=True)
        (scratch / output).replace(destination)


def build_command(args):
    command = [
        "python", "src/build_cohorts.py", "--events", str(args.events),
        "--event-definitions", str(args.event_definitions),
    ]
    if args.first_index:
        command.extend(("--first-index", args.first_index.isoformat()))
    command.extend(("--last-index", args.last_index.isoformat()))
    if args.output_root != Path.cwd():
        command.extend(("--output-root", str(args.output_root)))
    command.extend(("--threads", str(args.threads), "--memory-limit", args.memory_limit))
    return shlex.join(command)


def build(args, db, scratch, source_files):
    stats = ingest(db, args.events, scratch)
    first, last = make_calendar(
        db, stats["observed_start_at_utc"], stats["observed_through_at_utc"],
        args.first_index, args.last_index,
    )
    build_promotion_hours(db)
    build_episode_weeks(db)
    build_cohort_rows(db)
    checks, summary = validate(db)
    table1 = make_table1(db, last)
    all_eligible, ordered, unordered = table1
    last_index = summary[-1]
    for field in many_denominator_fields():
        if all_eligible[field] != last_index[field] or all_eligible[field] != ordered[field] + unordered[field]:
            raise ValueError(f"Table 1 does not reconcile for {field}")
    cohort_rows = sum(r["eligible_episodes"] for r in summary)
    promotion = rows(db, """
        SELECT count(*) AS hours, count(*) FILTER (WHERE hour_complete) AS complete_hours,
               count(*) FILTER (WHERE promotion_event_rows > 0) AS nonzero_hours,
               sum(promotion_event_rows) AS promotion_event_rows
        FROM promotion_hours
    """)[0]
    field_names = list(COHORT_FIELDS)
    first_post_index_field = field_names.index("issued_in_index_hour")
    manifest = {
        "schema_version": 1,
        "timezone": "UTC",
        "dependencies": {
            "python": platform.python_version(),
            "duckdb": duckdb.__version__,
            "install_command": f"python -m pip install duckdb=={duckdb.__version__}",
        },
        "build_command_from_repository_root": build_command(args),
        "sources": {"event_export": source_files[0][0], "event_definitions": source_files[1][0]},
        "source_coverage": stats,
        "index_calendar": {
            "first_index_at_utc": first, "last_index_at_utc": last, "indices": len(summary),
            "step_days": 7, "complete_seven_day_indices": sum(r["followup_complete"] for r in summary),
        },
        "boundary_rules": {
            "event_time": "Parse source timestamps with offsets and normalize to UTC. Use the recorded timestamps, including shipment timestamps at UTC midnight.",
            "pair_and_ties": "Partition by (customer_id, account_id). Bundle records sharing a pair and timestamp. Duplicate event names at that time contribute once to event presence. Different types at the same timestamp contribute to their respective flags. journey_steps_until_end does not determine order and is excluded from features.",
            "episode": "The first pair timestamp, any timestamp at least 60 elapsed days after the previous timestamp, and the first strictly later timestamp after shipment start a new episode. The shipment timestamp and its tied events belong to the episode being closed unless that timestamp opens a new episode after a gap.",
            "index_calendar": "Each Tuesday at 07:00 UTC through the specified last index. By default, start at the first such Tuesday at least 60 days after the earliest source timestamp. Include all candidate Tuesdays, including dispatch weeks.",
            "eligibility": "Episode start < cutoff, no shipment in the episode strictly before cutoff, and cutoff - 60 days < last episode event strictly before cutoff < cutoff. All logged event types count as activity. Future return is immaterial to eligibility.",
            "baseline": "Use only the eligible episode's observed events with timestamp < cutoff. A late event can start a new episode without rewriting earlier frozen rows. Observed episode starts near the beginning of the extract can be left-censored.",
            "issuance": "Same-episode promotion_created with cutoff <= event time < cutoff + 1 hour.",
            "shipment": "Same-episode order_shipped with cutoff <= event time < cutoff + 7 days.",
            "coverage": "No external coverage bounds were supplied. Treat the maximum event timestamp as the inclusive observed-through timestamp for the extract and assume coverage within its observed span. A half-open window is complete when its right endpoint is at or before that timestamp. Incomplete binary labels are null even when an observed event timestamp is available. Complete windows with no event of the required type have false labels.",
            "promotion_hours": "Full-log UTC hours [hour start, hour start + 1 hour). Include endpoint hours even when partially observed and include hours with zero events. Count customer and customer-account recipients independently of any cohort, stage, or episode filter.",
        },
        "stage_codes": {code: {"label": label, "event_names": names} for code, (label, names) in STAGES.items()},
        "event_mapping": {
            "promotion": "promotion_created", "shipment": "order_shipped", "shopping": SHOPPING,
            "catalog_contact": CATALOG,
            "dictionary_use": "Definitions describe the source. Operational flags use observed event_name strings, including promotion_created absent from the dictionary.",
            **dictionary_audit(db, source_definitions(args.event_definitions)),
        },
        "outputs": {
            COHORT_PATH.as_posix(): {
                "rows": cohort_rows, "key": KEY, "fields": COHORT_FIELDS,
                "baseline_fields": field_names[3:first_post_index_field],
                "post_index_fields": field_names[first_post_index_field:],
            },
            PROMOTION_PATH.as_posix(): {**promotion, "key": ["hour_start_at_utc"], "fields": PROMOTION_FIELDS},
            TABLE_PATH.as_posix(): {
                "rows": len(table1), "index_at_utc": last,
                "fields": {
                    k: description for k, description in TABLE1_FIELDS.items()
                },
            },
        },
        "validation_violation_counts": checks,
        "denominators_by_index": summary,
        "table1": table1,
        "february_1_checkpoints": checkpoint_report(db, summary),
    }
    for source, mtime_ns in source_files:
        current = Path(source["path"]).stat()
        if (current.st_size, current.st_mtime_ns) != (source["bytes"], mtime_ns):
            raise ValueError(f"Source changed after hashing: {source['path']}")
    print("Writing checked Parquet, Table 1, and audit manifest", flush=True)
    write_outputs(db, args.output_root, scratch, table1, manifest)
    print(f"Built {cohort_rows:,} rows across {len(summary)} indices", flush=True)
    print(json.dumps(manifest["february_1_checkpoints"], default=fmt_utc), flush=True)


def many_denominator_fields():
    return (
        "eligible_episodes", "issued_episodes", "issuance_unknown_episodes", "shipped_episodes",
        "shipment_unknown_episodes", "episodes_without_observed_same_episode_activity_7d",
    )


TABLE1_FIELDS = {
    "index_at_utc": "Latest requested index. The default is February 1, 2022, at 07:00 UTC.",
    "stratum": "All eligible episodes, prior order, or no prior order at that index.",
    "eligible_episodes": "Frozen cohort rows in the stratum.",
    "issuance_known_episodes": "Episodes with complete index-hour coverage.",
    "issued_episodes": "Known same-episode index-hour recipients.",
    "issuance_unknown_episodes": "Episodes with incomplete index-hour coverage.",
    "issuance_percent": "100 times issued_episodes divided by issuance_known_episodes.",
    "shipment_known_episodes": "Episodes with complete seven-day coverage.",
    "shipped_episodes": "Known same-episode seven-day shipments.",
    "shipment_unknown_episodes": "Episodes with incomplete seven-day coverage.",
    "shipment_percent": "100 times shipped_episodes divided by shipment_known_episodes.",
    "episodes_without_observed_same_episode_activity_7d": "Episodes without an event in the observed portion of their follow-up.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--event-definitions", type=Path, required=True)
    parser.add_argument("--first-index", type=date.fromisoformat, help="Optional first Tuesday date in UTC.")
    parser.add_argument("--last-index", type=date.fromisoformat, default=TARGET, help="Last Tuesday date in UTC.")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-limit", default="5GB")
    args = parser.parse_args()
    for requested in (args.first_index, args.last_index):
        if requested is not None and requested.weekday() != 1:
            parser.error("Index dates must be Tuesdays.")
    args.events = args.events.resolve(strict=True)
    args.event_definitions = args.event_definitions.resolve(strict=True)
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    source_files = [source_file(path) for path in (args.events, args.event_definitions)]

    with tempfile.TemporaryDirectory(prefix=".cohort-build-", dir=args.output_root) as directory:
        scratch = Path(directory)
        with duckdb.connect(str(scratch / "build.duckdb"), config={
            "TimeZone": "UTC", "threads": args.threads, "memory_limit": args.memory_limit,
            "preserve_insertion_order": "false", "temp_directory": str(scratch / "spill"),
        }) as db:
            build(args, db, scratch, source_files)


if __name__ == "__main__":
    main()
