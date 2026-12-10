"""Rebuild Task A's frozen cohorts under the locked noon-shipment convention."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

import build_cohorts as task_a


def rebuild_noon(events, event_definitions, output_root, original_manifest, *,
                 threads=4, memory_limit="5GB", before_shift=None):
    """Return the rebuilt Parquet paths and exact source/rebuild checks."""
    output_root = Path(output_root).resolve()
    original_root = Path(__file__).resolve().parents[1] / task_a.COHORT_PATH.parent
    if output_root == original_root.resolve():
        raise ValueError("Choose a separate folder for the noon rebuild.")

    source_paths = {"event_export": Path(events).resolve(strict=True),
                    "event_definitions": Path(event_definitions).resolve(strict=True)}
    source_files = {name: task_a.source_file(path)
                    for name, path in source_paths.items()}
    for name, (actual, _) in source_files.items():
        expected = original_manifest["sources"][name]
        if any(actual[field] != expected[field] for field in ("bytes", "sha256")):
            raise ValueError(f"Input differs from Task A's manifest: {actual['path']}")

    output_root.mkdir(parents=True, exist_ok=True)
    output_names = (task_a.COHORT_PATH.name, task_a.PROMOTION_PATH.name)
    with TemporaryDirectory(prefix=".noon-rebuild-", dir=output_root) as directory:
        scratch = Path(directory)
        with duckdb.connect(str(scratch / "build.duckdb"), config={
            "TimeZone": "UTC", "threads": threads, "memory_limit": memory_limit,
            "preserve_insertion_order": "false", "temp_directory": str(scratch / "spill"),
        }) as db:
            source_coverage = task_a.ingest(db, source_paths["event_export"], scratch)
            normalized_coverage = {
                key: task_a.fmt_utc(value) if isinstance(value, datetime) else value
                for key, value in source_coverage.items()
            }
            if normalized_coverage != original_manifest["source_coverage"]:
                raise ValueError("Typed input coverage differs from Task A's manifest.")
            if before_shift is not None:
                before_shift(db)

            shipment = task_a.sql_literal(original_manifest["event_mapping"]["shipment"])
            db.execute(f"""
                CREATE OR REPLACE VIEW raw_events AS
                SELECT * REPLACE (
                    CASE WHEN event_name = {shipment}
                              AND event_at = date_trunc('day', event_at)
                         THEN event_at + INTERVAL 12 HOUR ELSE event_at END AS event_at
                )
                FROM read_parquet({task_a.sql_literal(scratch / 'raw.parquet')})
            """)
            shifted_shipments, remaining_midnight = db.execute(f"""
                SELECT count(*) FILTER (WHERE event_at::TIME = TIME '12:00:00'),
                       count(*) FILTER (WHERE event_at = date_trunc('day', event_at))
                FROM raw_events WHERE event_name = {shipment}
            """).fetchone()
            if remaining_midnight or shifted_shipments != source_coverage["shipment_rows_at_midnight_utc"]:
                raise ValueError("Noon timestamp counts disagree with Task A's source coverage.")

            calendar = original_manifest["index_calendar"]
            first, last = (datetime.fromisoformat(calendar[field]).date()
                           for field in ("first_index_at_utc", "last_index_at_utc"))
            task_a.make_calendar(db, source_coverage["observed_start_at_utc"],
                                 source_coverage["observed_through_at_utc"], first, last)
            task_a.build_promotion_hours(db)
            task_a.build_episode_weeks(db)
            task_a.build_cohort_rows(db)
            validation, denominators = task_a.validate(db)
            if len(denominators) != calendar["indices"]:
                raise ValueError("Rebuilt grid differs from Task A's index count.")

            print("Writing checked noon-shipment cohorts", flush=True)
            task_a.export_parquet(
                db, "cohort_rows", scratch / output_names[0],
                (*task_a.BASELINE_TIMESTAMPS, "index_at_utc",
                 "first_index_hour_promotion_at_utc", "shipment_at_utc"), task_a.KEY,
            )
            task_a.export_parquet(db, "promotion_hours", scratch / output_names[1],
                                  ("hour_start_at_utc",), ("hour_start_at_utc",))

        for source, mtime_ns in source_files.values():
            current = Path(source["path"]).stat()
            if (current.st_size, current.st_mtime_ns) != (source["bytes"], mtime_ns):
                raise ValueError(f"Source changed after hashing: {source['path']}")
        for name in output_names:
            (scratch / name).replace(output_root / name)

    return {
        "cohorts": output_root / output_names[0],
        "promotion_hours": output_root / output_names[1],
        "shifted_shipment_rows": shifted_shipments,
        "remaining_midnight_shipment_rows": remaining_midnight,
        "validation_violation_counts": validation,
        "denominators_by_index": denominators,
    }


def compare_membership(db, original_cohort, noon_cohort):
    """Compare pair membership and same-pair outcome changes at every cutoff."""
    comparisons = task_a.rows(db, """
        WITH original AS (
            SELECT index_at_utc, customer_id, account_id, episode_start_at_utc,
                   issued_in_index_hour, shipped_within_7d
            FROM read_parquet(?)
        ), shifted AS (
            SELECT index_at_utc, customer_id, account_id, episode_start_at_utc,
                   issued_in_index_hour, shipped_within_7d
            FROM read_parquet(?)
        )
        SELECT index_at_utc,
               count(a.customer_id) AS original_eligible,
               count(b.customer_id) AS noon_eligible,
               count(*) FILTER (WHERE a.customer_id IS NOT NULL AND b.customer_id IS NOT NULL)
                   AS shared_pairs,
               count(*) FILTER (WHERE a.customer_id IS NULL) AS gained_pairs,
               count(*) FILTER (WHERE b.customer_id IS NULL) AS lost_pairs,
               count(*) FILTER (WHERE a.episode_start_at_utc <> b.episode_start_at_utc)
                   AS shared_pairs_with_changed_episode_start,
               count(*) FILTER (WHERE a.issued_in_index_hour) AS original_issued,
               count(*) FILTER (WHERE b.issued_in_index_hour) AS noon_issued,
               count(*) FILTER (WHERE a.shipped_within_7d) AS original_shipped,
               count(*) FILTER (WHERE b.shipped_within_7d) AS noon_shipped,
               count(*) FILTER (WHERE a.customer_id IS NULL AND b.shipped_within_7d)
                   AS gained_pairs_shipped,
               count(*) FILTER (WHERE b.customer_id IS NULL AND a.shipped_within_7d)
                   AS lost_pairs_shipped,
               count(*) FILTER (WHERE NOT a.shipped_within_7d AND b.shipped_within_7d)
                   AS shared_pairs_newly_shipped,
               count(*) FILTER (WHERE a.shipped_within_7d AND NOT b.shipped_within_7d)
                   AS shared_pairs_no_longer_shipped
        FROM original a FULL JOIN shifted b USING (index_at_utc, customer_id, account_id)
        GROUP BY index_at_utc ORDER BY index_at_utc
    """, [str(original_cohort), str(noon_cohort)])
    for row in comparisons:
        if (row["shared_pairs"] + row["lost_pairs"] != row["original_eligible"]
                or row["shared_pairs"] + row["gained_pairs"] != row["noon_eligible"]):
            raise ValueError(f"Pair membership does not reconcile at {row['index_at_utc']}.")
        original_shipments_on_noon_membership = (
            row["original_shipped"] - row["lost_pairs_shipped"] + row["gained_pairs_shipped"]
        )
        if (original_shipments_on_noon_membership + row["shared_pairs_newly_shipped"]
                - row["shared_pairs_no_longer_shipped"] != row["noon_shipped"]):
            raise ValueError(f"Shipment changes do not reconcile at {row['index_at_utc']}.")
    return comparisons
