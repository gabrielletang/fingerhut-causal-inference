"""Descriptive February 1 issuance and raw February 11 targeting checks."""

from datetime import datetime, timedelta, timezone

from build_cohorts import rows


RECEIPT_DATE = datetime(2022, 2, 11)


def selection_rows(db, manifest, cohort_path, cutoff):
    """Audit later promotions after the locked follow-up using A's UTC raw_events view."""
    if cutoff.tzinfo is not None:
        cutoff = cutoff.astimezone(timezone.utc).replace(tzinfo=None)
    issuance = rows(db, """
        WITH strata AS (
            SELECT prior_order, issued_in_index_hour, shipped_within_7d, activity_recency_days,
                CASE WHEN activity_recency_days < 1 THEN '[0,1)'
                     WHEN activity_recency_days < 7 THEN '[1,7)'
                     WHEN activity_recency_days < 30 THEN '[7,30)'
                     ELSE '[30,60)' END AS activity_recency_bin
            FROM read_parquet(?) WHERE index_at_utc = ?
        )
        SELECT 'issuance' AS variant, prior_order, activity_recency_bin,
               count(*) AS eligible_episodes,
               count_if(issued_in_index_hour) AS issued_episodes,
               100.0 * avg(issued_in_index_hour::INT) AS issuance_risk_pct,
               count_if(shipped_within_7d) AS shipped_episodes,
               100.0 * avg(shipped_within_7d::INT) AS observed_risk_pct
        FROM strata
        GROUP BY GROUPING SETS ((prior_order, activity_recency_bin), (prior_order), ())
        ORDER BY prior_order, activity_recency_bin IS NULL, min(activity_recency_days)
    """, [str(cohort_path), cutoff])

    mapping = manifest["event_mapping"]
    receipt_end = RECEIPT_DATE + timedelta(days=1)
    hours = rows(db, """
        SELECT date_trunc('hour', event_at) AS future_receipt_hour_utc,
               count(*) AS future_receipt_event_rows,
               count(DISTINCT (customer_id, account_id)) AS future_receipt_pairs
        FROM raw_events WHERE event_name = ? AND event_at >= ? AND event_at < ?
        GROUP BY 1 ORDER BY future_receipt_pairs DESC, future_receipt_hour_utc
    """, [mapping["promotion"], RECEIPT_DATE, receipt_end])
    if not hours or (len(hours) > 1 and hours[0]["future_receipt_pairs"] == hours[1]["future_receipt_pairs"]):
        raise ValueError("The February 11 raw log has no unique peak promotion hour.")
    peak = hours[0]["future_receipt_hour_utc"]
    outcome_end = cutoff + timedelta(days=7)
    if RECEIPT_DATE < outcome_end:
        raise ValueError("The later-receipt check must follow the locked shipment window.")

    receipt = rows(db, """
        WITH params AS (
            SELECT ?::TIMESTAMP AS cutoff, ?::TIMESTAMP AS outcome_end,
                   ?::TIMESTAMP AS receipt_start, ?::TIMESTAMP AS receipt_end,
                   ?::TIMESTAMP AS peak, ? AS promotion_event, ? AS shipment_event
        ), target AS MATERIALIZED (
            SELECT customer_id, account_id, last_activity_at_utc,
                   issued_in_index_hour, shipped_within_7d
            FROM read_parquet(?), params WHERE index_at_utc = cutoff
        ), tied AS (
            SELECT customer_id, account_id, last_activity_at_utc, event_at,
                   bool_or(event_name = promotion_event) AS promo,
                   bool_or(event_name = shipment_event) AS ship
            FROM raw_events JOIN target USING (customer_id, account_id), params
            WHERE event_at >= cutoff AND event_at < receipt_end
            GROUP BY customer_id, account_id, last_activity_at_utc, event_at
        ), previous AS (
            SELECT *, lag(event_at, 1, last_activity_at_utc) OVER pair_time AS previous_at,
                      lag(ship, 1, false) OVER pair_time AS previous_shipped
            FROM tied
            WINDOW pair_time AS (PARTITION BY customer_id, account_id ORDER BY event_at)
        ), attached AS (
            SELECT *, event_at < coalesce(
                min(event_at) FILTER (WHERE previous_shipped
                    OR event_at >= previous_at + INTERVAL 60 DAY)
                    OVER (PARTITION BY customer_id, account_id), TIMESTAMP 'infinity'
                ) AS in_frozen_episode
            FROM previous
        ), raw_flags AS (
            SELECT customer_id, account_id,
                   bool_or(ship AND event_at < outcome_end) AS pair_ship,
                   bool_or(ship AND event_at < outcome_end AND in_frozen_episode) AS episode_ship,
                   bool_or(promo AND event_at >= receipt_start) AS day_pair_receipt,
                   bool_or(promo AND event_at >= receipt_start AND in_frozen_episode) AS day_episode_receipt,
                   bool_or(promo AND event_at >= peak AND event_at < peak + INTERVAL 1 HOUR) AS peak_pair_receipt,
                   bool_or(promo AND event_at >= peak AND event_at < peak + INTERVAL 1 HOUR
                       AND in_frozen_episode) AS peak_episode_receipt
            FROM attached, params GROUP BY customer_id, account_id
        ), variants AS (
            SELECT variant, issued_in_index_hour, shipped_within_7d,
                   coalesce(pair_ship, false) AS pair_ship,
                   coalesce(episode_ship, false) AS episode_ship,
                   coalesce(CASE variant
                       WHEN 'peak_hour_pair' THEN peak_pair_receipt
                       WHEN 'peak_hour_episode' THEN peak_episode_receipt
                       WHEN 'utc_day_pair' THEN day_pair_receipt
                       WHEN 'utc_day_episode' THEN day_episode_receipt
                   END, false) AS future_receipt
            FROM target LEFT JOIN raw_flags USING (customer_id, account_id),
                (VALUES ('peak_hour_pair'), ('peak_hour_episode'), ('utc_day_pair'), ('utc_day_episode')) v(variant)
        )
        SELECT variant, issued_in_index_hour, future_receipt, count(*) AS eligible_episodes,
               count_if(shipped_within_7d) AS shipped_episodes,
               100.0 * avg(shipped_within_7d::INT) AS observed_risk_pct,
               count_if(pair_ship) AS raw_pair_shipped_episodes,
               count_if(episode_ship) AS raw_same_episode_shipped_episodes,
               count_if(episode_ship IS DISTINCT FROM shipped_within_7d) AS raw_outcome_mismatches
        FROM variants
        GROUP BY GROUPING SETS ((variant, issued_in_index_hour, future_receipt), (variant, future_receipt))
        ORDER BY variant, issued_in_index_hour, future_receipt
    """, [cutoff, outcome_end, RECEIPT_DATE, receipt_end, peak,
          mapping["promotion"], mapping["shipment"], str(cohort_path)])
    if any(entry["raw_outcome_mismatches"] for entry in receipt):
        raise ValueError("Raw episode shipment flags disagree with the frozen February 1 cohort.")

    for entry in receipt:
        if entry["variant"].startswith("peak_hour"):
            entry["future_receipt_hour_utc"] = peak
    peak_row = dict(hours[0], variant="peak_hour_full_log")
    if len(hours) > 1:
        peak_row["next_highest_future_receipt_pairs"] = hours[1]["future_receipt_pairs"]
    return [dict(entry, check="recipient_selection", index_at_utc=cutoff)
            for entry in [*issuance, peak_row, *receipt]]
