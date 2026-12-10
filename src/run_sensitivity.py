#!/usr/bin/env python3
"""Run the locked Fingerhut sensitivity checks using Task A's frozen inputs."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

import duckdb
import yaml

import build_cohorts as builder


ROOT = Path(__file__).resolve().parents[1]


def utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def stamp(value):
    return utc(value).isoformat().replace('+00:00', 'Z')


def dates_text(dates):
    return '|'.join(stamp(day) for day in dates)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def quantile(values, probability):
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    return ordered[lower] + (index - lower) * (ordered[math.ceil(index)] - ordered[lower])


def connect(threads=4):
    return duckdb.connect(config={'TimeZone': 'UTC', 'threads': threads, 'memory_limit': '4GB'})


def bin_sql(field, edges):
    bounds = [edge for edge in edges[1:] if edge is not None]
    comparisons = ' '.join(f'WHEN {field} < {edge} THEN {index}'
                           for index, edge in enumerate(bounds))
    return f'CASE {comparisons} ELSE {len(bounds)} END'


class Counts(NamedTuple):
    episodes: int
    issued: int
    shipped: int


def sum_counts(cells):
    return Counts(*(sum(values) for values in zip(*cells))) if cells else Counts(0, 0, 0)


@dataclass
class Cohorts:
    dates: list
    cells: dict
    mature: dict
    days: int


def load_cells(db, path, config, manifest, *, original):
    standard = config['standardization']
    stage_levels = standard['categorical_levels']['highest_stage']
    stage_sql = ', '.join(map(str, stage_levels))
    age = bin_sql('episode_age_days', standard['bins']['episode_age_days_edges'])
    recency = bin_sql('activity_recency_days', standard['bins']['activity_recency_days_edges'])
    lower, upper = standard['baseline_validation']['activity_recency_days_open_interval']
    min_age = standard['baseline_validation']['episode_age_days_exclusive_lower_bound']
    fields = config['sources']['cohorts']
    outcome, complete = fields['outcome'], fields['outcome_complete']
    rows = db.execute(f'''
        SELECT index_at_utc, prior_order, highest_stage, {age} AS age_bin,
               {recency} AS recency_bin, count(*) AS episodes,
               countif(issued_in_index_hour) AS issued,
               countif({outcome}) AS shipped,
               countif({complete}) AS complete,
               countif(prior_order IS NULL OR highest_stage IS NULL
                   OR highest_stage NOT IN ({stage_sql})
                   OR episode_age_days IS NULL OR activity_recency_days IS NULL
                   OR NOT isfinite(episode_age_days) OR NOT isfinite(activity_recency_days)
                   OR episode_age_days <= {min_age}
                   OR activity_recency_days <= {lower} OR activity_recency_days >= {upper}
                   OR activity_recency_days > episode_age_days) AS invalid_baseline,
               countif({complete} IS NULL OR {complete} <> ({outcome} IS NOT NULL)
                   OR index_hour_complete IS DISTINCT FROM true
                   OR issued_in_index_hour IS NULL) AS invalid_labels
        FROM read_parquet(?) GROUP BY ALL ORDER BY 1, 2, 3, 4, 5
    ''', [str(path)]).fetchall()
    checkpoints = {utc(row['index_at_utc']): row for row in manifest['denominators_by_index']}
    dates = sorted(checkpoints)
    expected = config['calendar']
    step = timedelta(days=expected['step_days'])
    first, last = utc(expected['first_index_at_utc']), utc(expected['last_index_at_utc'])
    if (dates != [first + i * step for i in range(expected['candidate_dates'])]
            or dates[-1] != last or last != utc(config['estimand']['index_at_utc'])):
        raise ValueError('Manifest calendar differs from the locked YAML')
    horizon = config['estimand']['outcome']['horizon_days']
    observed_through = utc(manifest['source_coverage']['observed_through_at_utc'])
    cells = {day: {} for day in dates}
    complete_by_date = dict.fromkeys(dates, 0)
    for day, prior, stage, age_bin, recency_bin, n, issued, shipped, complete_n, invalid, labels in rows:
        if invalid or labels or day not in cells:
            raise ValueError(f'Invalid cohort records at {day}: {invalid=} {labels=}')
        cells[day][(prior, stage, age_bin, recency_bin)] = Counts(n, issued, shipped)
        complete_by_date[day] += complete_n
    mature = {}
    for day, daily in cells.items():
        totals = sum_counts(list(daily.values()))
        mature[day] = (day + timedelta(days=horizon) <= observed_through
                       and totals.episodes > 0 and complete_by_date[day] == totals.episodes)
        if original:
            expected_counts = tuple(checkpoints[day][name] for name in
                                    ('eligible_episodes', 'issued_episodes', 'shipped_episodes'))
            if totals != expected_counts or mature[day] != checkpoints[day]['followup_complete']:
                raise ValueError(f'Frozen cohort does not reconcile with Task A at {day}')
    if sum(mature.values()) != expected['manifest_complete_seven_day_dates']:
        raise ValueError('Cohort dates do not match the locked maturity check')
    return Cohorts(dates, cells, mature, horizon)


@dataclass
class Fit:
    origin: datetime
    slots: list
    donors: list
    skipped: dict
    risks: dict
    qualifying: dict
    reason: str


def fit_rolling(cohorts, weeks, config):
    step = timedelta(days=config['calendar']['step_days'])
    horizon = timedelta(days=cohorts.days)
    rules = config['comparison_dates']['rolling_training']
    support = config['standardization']['support']
    fits = {}
    for origin in cohorts.dates:
        slots = [origin - offset * step for offset in range(weeks, 0, -1)
                 if origin - offset * step in cohorts.cells]
        donors, skipped = [], {}
        for day in slots:
            if not cohorts.cells[day]:
                skipped[day] = 'empty cohort'
            elif not cohorts.mature[day] or day + horizon > origin:
                skipped[day] = 'outcome not mature at origin'
            else:
                donors.append(day)
        risks, qualifying = {}, {}
        reason = ''
        if len(donors) < rules['minimum_usable_training_dates']:
            reason = 'fewer than minimum usable dates'
        else:
            for cell in sorted(cohorts.cells[origin]):
                contributions = [(day, cohorts.cells[day][cell]) for day in donors
                                 if cell in cohorts.cells[day] and cohorts.cells[day][cell].episodes
                                 >= support['minimum_episodes_per_cell_per_training_date']]
                qualifying[cell] = contributions
                if len(contributions) >= support['minimum_qualifying_dates_per_cell']:
                    risks[cell] = fmean(counts.shipped / counts.episodes for _, counts in contributions)
        fits[origin] = Fit(origin, slots, donors, skipped, risks, qualifying, reason)
    return fits


def supported_metrics(cells, risks, supported):
    counts = sum_counts([cells[cell] for cell in supported])
    observed = ratio(counts.shipped, counts.episodes)
    prediction = ratio(math.fsum(cells[cell].episodes * risks[cell]
                                for cell in sorted(supported)), counts.episodes)
    return counts, observed, prediction


def point_metrics(cells, risks):
    all_counts = sum_counts(list(cells.values()))
    supported = cells.keys() & risks.keys()
    counts, observed, prediction = supported_metrics(cells, risks, supported)
    excluded = all_counts.episodes - counts.episodes
    full_observed = ratio(all_counts.shipped, all_counts.episodes)
    unsupported = ratio(excluded, all_counts.episodes)
    share = ratio(counts.episodes, all_counts.episodes)
    row = {
        'eligible_episodes': all_counts.episodes, 'issued_episodes': all_counts.issued,
        'shipped_episodes': all_counts.shipped, 'issuance_risk': ratio(all_counts.issued, all_counts.episodes),
        'observed_risk': full_observed, 'supported_episodes': counts.episodes,
        'supported_fraction': share, 'supported_shipped_episodes': counts.shipped,
        'unsupported_episodes': excluded, 'unsupported_fraction': unsupported,
        'unsupported_observed_risk': ratio(all_counts.shipped - counts.shipped, excluded),
        'supported_observed_risk': observed, 'supported_forecast_risk': prediction,
    }
    if all_counts.episodes:
        low = share * (prediction or 0)
        high = low + unsupported
        row.update(full_forecast_risk_lb=low, full_forecast_risk_ub=high,
                   full_gap_pp_lb=100 * (full_observed - high),
                   full_gap_pp_ub=100 * (full_observed - low))
    if prediction is not None:
        row['supported_gap_pp'] = 100 * (observed - prediction)
    return row


def score_variant(cohorts, fits, weeks, name, config, include_cell=lambda cell: True):
    prediction_config = config['calendar_prediction_uncertainty']
    horizon = timedelta(days=cohorts.days)
    errors = {}
    output = []
    for origin, fit in fits.items():
        cells = {cell: counts for cell, counts in cohorts.cells[origin].items() if include_cell(cell)}
        point = point_metrics(cells, fit.risks)
        eligible_errors = {day: value for day, value in errors.items() if day + horizon <= origin}
        reason = fit.reason
        if not reason and not cells:
            reason = 'empty target subgroup'
        if not reason and not point['supported_episodes']:
            reason = 'no supported target episodes'
        row = {
            'record_type': 'forecast' if origin == cohorts.dates[-1] else 'rolling_origin',
            'variant': name, 'index_at_utc': stamp(origin), 'lookback_weeks': weeks,
            'calendar_slots': len(fit.slots), 'slot_dates_utc': dates_text(fit.slots),
            'training_dates': len(fit.donors), 'donor_dates_utc': dates_text(fit.donors),
            'skipped_slots': '|'.join(f'{stamp(day)} {why}' for day, why in fit.skipped.items()),
            'full_lookback': len(fit.slots) == weeks, 'followup_complete': cohorts.mature[origin],
            'forecast_unavailable_reason': reason, **point,
            'calibration_n': len(eligible_errors),
            'calibration_first_utc': stamp(min(eligible_errors)) if eligible_errors else '',
            'calibration_last_utc': stamp(max(eligible_errors)) if eligible_errors else '',
        }
        if len(eligible_errors) < prediction_config['min_calibration_dates']:
            row['interval_unavailable_reason'] = 'fewer than minimum calibration dates'
        elif point['supported_forecast_risk'] is None:
            row['interval_unavailable_reason'] = 'no supported target forecast'
        else:
            low_error, high_error = (quantile(eligible_errors.values(), q)
                                     for q in prediction_config['quantiles'])
            lower_clip, upper_clip = prediction_config['clip_risk_endpoints_to']
            forecast = point['supported_forecast_risk']
            low, high = [max(lower_clip, min(upper_clip, forecast + error))
                         for error in (low_error, high_error)]
            row.update(calibration_error_risk_lb=low_error, calibration_error_risk_ub=high_error,
                       supported_prediction_risk_lb=low, supported_prediction_risk_ub=high,
                       supported_prediction_gap_pp_lb=100 * (point['supported_observed_risk'] - high),
                       supported_prediction_gap_pp_ub=100 * (point['supported_observed_risk'] - low))
            full_low = point['supported_fraction'] * low
            full_high = point['supported_fraction'] * high + point['unsupported_fraction']
            row.update(full_prediction_risk_lb=full_low, full_prediction_risk_ub=full_high,
                       full_prediction_gap_pp_lb=100 * (point['observed_risk'] - full_high),
                       full_prediction_gap_pp_ub=100 * (point['observed_risk'] - full_low))
        output.append(row)
        if not reason and cohorts.mature[origin] and len(fit.slots) == weeks:
            errors[origin] = point['supported_observed_risk'] - point['supported_forecast_risk']
    return output


def cell_audit_rows(cohorts, fits, variant):
    for origin, fit in fits.items():
        for cell, contributions in fit.qualifying.items():
            prior, stage, age, recency = cell
            yield {
                'record_type': 'cell_support', 'variant': variant, 'index_at_utc': stamp(origin),
                'prior_order': prior, 'highest_stage': stage, 'episode_age_bin': age,
                'activity_recency_bin': recency, 'eligible_episodes': cohorts.cells[origin][cell].episodes,
                'qualifying_dates': len(contributions),
                'cell_contributing_dates_utc': dates_text(day for day, _ in contributions),
                'cell_contributing_counts': '|'.join(str(n.episodes) for _, n in contributions),
                'cell_forecast_risk': fit.risks.get(cell), 'cell_supported': cell in fit.risks,
            }


def write_csv(destination, rows):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = destination.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pair_lookbacks(cohorts, short_fits, long_fits, short_weeks, long_weeks):
    pairs = []
    target = cohorts.dates[-1]
    for day in cohorts.dates:
        short, long = short_fits[day], long_fits[day]
        if (len(short.slots) != short_weeks or len(long.slots) != long_weeks
                or not short.donors or not long.donors or not cohorts.mature[day]
                or day != target and day + timedelta(days=cohorts.days) > target):
            continue
        cells = cohorts.cells[day]
        common = short.risks.keys() & long.risks.keys()
        counts, observed, short_risk = supported_metrics(cells, short.risks, common)
        _, _, long_risk = supported_metrics(cells, long.risks, common)
        short_gap = 100 * (observed - short_risk) if observed is not None else None
        long_gap = 100 * (observed - long_risk) if observed is not None else None
        pairs.append(dict(
            record_type='paired_target' if day == target else 'paired_placebo',
            variant='locked_12w_vs_26w', index_at_utc=stamp(day),
            eligible_episodes=sum_counts(list(cells.values())).episodes,
            short_supported_episodes=sum_counts([cells[cell] for cell in short.risks]).episodes,
            long_supported_episodes=sum_counts([cells[cell] for cell in long.risks]).episodes,
            supported_episodes=counts.episodes,
            supported_fraction=ratio(counts.episodes, sum_counts(list(cells.values())).episodes),
            supported_shipped_episodes=counts.shipped, supported_observed_risk=observed,
            short_forecast_risk=short_risk, long_forecast_risk=long_risk,
            short_gap_pp=short_gap, long_gap_pp=long_gap,
            long_minus_short_gap_pp=long_gap - short_gap if observed is not None else None,
            forecast_unavailable_reason='' if observed is not None else 'empty support intersection',
        ))
    placebos = [row for row in pairs if row['record_type'] == 'paired_placebo'
                and row['supported_episodes']]
    if placebos:
        summary = dict(record_type='paired_placebo_summary', variant='locked_12w_vs_26w',
                       index_at_utc=stamp(target), calibration_n=len(placebos),
                       calibration_first_utc=placebos[0]['index_at_utc'],
                       calibration_last_utc=placebos[-1]['index_at_utc'],
                       long_minus_short_gap_pp=fmean(row['long_minus_short_gap_pp'] for row in placebos))
        for label in ('short', 'long'):
            errors = [row[f'{label}_gap_pp'] for row in placebos]
            summary.update({
                f'{label}_mean_error_pp': fmean(errors),
                f'{label}_mean_absolute_error_pp': fmean(map(abs, errors)),
                f'{label}_root_mean_square_error_pp': math.sqrt(fmean(e * e for e in errors)),
            })
        pairs.append(summary)
    return pairs


def verify_target(row, expected):
    observed = tuple(row[field] for field in ('eligible_episodes', 'issued_episodes', 'shipped_episodes'))
    if observed != expected:
        raise ValueError(f"{row['variant']} checkpoints differ: {observed} vs {expected}")


def normalized_rows(rows):
    for row in rows:
        yield {key: stamp(value) if isinstance(value, datetime) else value
               for key, value in row.items()}


def full_analysis(config, manifest, cohort_path, cohorts, fits, reference):
    from sensitivity_demand import demand_rows
    from sensitivity_rebuild import compare_membership, rebuild_noon
    from sensitivity_selection import selection_rows

    checks = config['task_d_checks']
    short_weeks, long_weeks = checks['lookback']['compare_weeks']
    target = cohorts.dates[-1]
    rolling = config['comparison_dates']['rolling_training']
    assert fits[target].donors[0] == utc(rolling['february_1_first_donor_slot_at_utc'])
    assert fits[target].donors[-1] == utc(rolling['february_1_last_donor_slot_at_utc'])
    locked_target = config['estimand']['target_checkpoints']
    verify_target(reference[-1], tuple(locked_target[key] for key in
                ('eligible_episodes', 'issued_episodes', 'shipped_episodes')))
    longer = fit_rolling(cohorts, long_weeks, config)
    assert longer[target].donors[0] == utc(checks['lookback']['alternative_february_1_first_donor_slot_at_utc'])
    rows = reference + score_variant(cohorts, longer, long_weeks, 'locked_26w', config)
    pairs = pair_lookbacks(cohorts, fits, longer, short_weeks, long_weeks)
    assert pairs[0]['index_at_utc'] == checks['lookback']['first_full_26_week_calendar_placebo_at_utc']
    rows.extend(pairs)

    advanced = checks['advanced_stage_fulfillment']
    stages = set(advanced['primary_subset']['highest_stage'])
    recency_bin = config['standardization']['bins']['activity_recency_days_edges'].index(1)

    def in_advanced(cell):
        return cell[0] == advanced['primary_subset']['prior_order'] and cell[1] in stages

    subgroups = (
        ('locked_advanced_12w', in_advanced, (6113, 173, 1008)),
        ('all_prior_order_12w', lambda cell: cell[0] == advanced['parent_reference']['prior_order'],
         tuple(advanced['parent_february_1_manifest_checkpoints'][key] for key in
               ('eligible_episodes', 'issued_episodes', 'shipped_episodes'))),
        ('earlier_advanced_recency_ge_1_12w', lambda cell: in_advanced(cell) and cell[3] >= recency_bin,
         (5486, 0, 552)),
    )
    for variant, condition, expected in subgroups:
        subgroup = score_variant(cohorts, fits, short_weeks, variant, config, condition)
        verify_target(subgroup[-1], expected)
        rows.extend(subgroup)

    def raw_checks(db):
        print('Checking pre-dispatch demand and recipient selection in the original events', flush=True)
        demand = demand_rows(db, manifest, checks['pre_dispatch_demand'], fits[target].donors, target)
        selection = selection_rows(db, manifest, cohort_path, target)
        rows.extend(dict(row, record_type=row['section'], variant=row['metric']) for row in demand)
        rows.extend(dict(row, record_type=row['check']) for row in selection)

    sources = manifest['sources']
    protected = [cohort_path, ROOT / config['sources']['promotion_hours']['manifest_output'],
                 ROOT / config['task_b_input'], ROOT / config['sources']['table1']['manifest_output']]
    hashes = {path: sha256(path) for path in protected}
    noon = rebuild_noon(sources['event_export']['path'], sources['event_definitions']['path'],
                        cohort_path.parent / 'sensitivity_noon', manifest, before_shift=raw_checks)
    with connect() as db:
        shifted = load_cells(db, noon['cohorts'], config, manifest, original=False)
        membership = compare_membership(db, cohort_path, noon['cohorts'])
        hour_diff = db.execute('''
            SELECT count(*) FROM (
                (SELECT * FROM read_parquet(?) EXCEPT ALL SELECT * FROM read_parquet(?))
                UNION ALL
                (SELECT * FROM read_parquet(?) EXCEPT ALL SELECT * FROM read_parquet(?))
            )
        ''', [str(protected[1]), str(noon['promotion_hours']),
              str(noon['promotion_hours']), str(protected[1])]).fetchone()[0]
    if hour_diff or any(sha256(path) != digest for path, digest in hashes.items()):
        raise ValueError('Task A output preservation or unchanged promotion-hour check failed')
    for day, row in zip(cohorts.dates, membership, strict=True):
        if utc(row['index_at_utc']) != day:
            raise ValueError('Timestamp membership comparison does not match the frozen calendar')
        for samples, prefix in ((cohorts, 'original'), (shifted, 'noon')):
            expected = tuple(row[f'{prefix}_{field}'] for field in ('eligible', 'issued', 'shipped'))
            if sum_counts(list(samples.cells[day].values())) != expected:
                raise ValueError(f'Membership totals do not match the model inputs at {day}')
    shifted_fits = fit_rolling(shifted, short_weeks, config)
    rows.extend(score_variant(shifted, shifted_fits, short_weeks, 'noon_12w', config))
    rows.extend(dict(row, record_type='timestamp_membership', variant='midnight_vs_noon') for row in membership)
    rows.extend(dict(record_type='validation', variant=name, validation_count=value)
                for name, value in noon['validation_violation_counts'].items())
    rows.extend(dict(record_type='validation', variant=name, validation_count=value) for name, value in (
        ('shipment_rows_shifted_to_noon', noon['shifted_shipment_rows']),
        ('shipment_rows_remaining_at_midnight', noon['remaining_midnight_shipment_rows']),
        ('promotion_hour_rows_different', hour_diff),
        ('preserved_task_a_outputs', len(hashes)),
    ))
    for path, digest in hashes.items():
        rows.append(dict(record_type='validation', variant='preserved_task_a_sha256',
                         file_path=path.relative_to(ROOT).as_posix(), sha256=digest))
    rows.extend(cell_audit_rows(cohorts, fits, 'locked_12w'))
    rows.extend(cell_audit_rows(cohorts, longer, 'locked_26w'))
    rows.extend(cell_audit_rows(shifted, shifted_fits, 'noon_12w'))
    return list(normalized_rows(rows))


def reconcile_c(destination, primary_path):
    with destination.open(newline='', encoding='utf-8') as stream:
        sensitivity = list(csv.DictReader(stream))
    reference, = (row for row in sensitivity if row['record_type'] == 'forecast'
                  and row['variant'] == 'locked_12w')
    primary_bytes = primary_path.read_bytes()
    primary, = (row for row in csv.DictReader(primary_bytes.decode('utf-8-sig').splitlines())
                if row['method'] == 'locked_primary' and row['role'] == 'factual'
                and row['index_at_utc'] == reference['index_at_utc'])
    entries = []

    def record(metric, value, c_value):
        numeric = isinstance(value, (int, float))
        delta = value - c_value if numeric else None
        matches = abs(delta) <= 1e-12 if numeric else value == c_value
        entries.append(dict(record_type='reconciliation', variant='task_c_locked_primary',
                            index_at_utc=reference['index_at_utc'], reconciliation_metric=metric,
                            independent_value=value, task_c_value=c_value, independent_minus_task_c=delta,
                            reconciliation_match=matches, sha256=hashlib.sha256(primary_bytes).hexdigest()))

    record('donor_dates_utc', reference['donor_dates_utc'], '|'.join(json.loads(primary['training_dates_utc'])))
    for independent, c_field in (
        ('training_dates', 'training_date_count'),
        ('eligible_episodes', 'target_episodes'),
        ('supported_episodes', 'supported_episodes'),
        ('supported_episodes', 'supported_observed_denominator'),
        ('supported_episodes', 'supported_predicted_denominator'),
        ('supported_shipped_episodes', 'supported_observed_shipments'),
        ('unsupported_episodes', 'excluded_episodes'),
        ('calibration_n', 'calibration_dates'),
    ):
        record(c_field, int(reference[independent]), int(primary[c_field]))
    for independent, c_field in (
        ('supported_observed_risk', 'supported_observed_risk'),
        ('supported_forecast_risk', 'supported_predicted_risk'),
        ('supported_gap_pp', 'signed_error_pp'),
        ('full_forecast_risk_lb', 'full_predicted_risk_lower'),
        ('full_forecast_risk_ub', 'full_predicted_risk_upper'),
        ('full_gap_pp_lb', 'full_gap_lower_pp'),
        ('full_gap_pp_ub', 'full_gap_upper_pp'),
        ('supported_prediction_risk_lb', 'supported_risk_interval_lower'),
        ('supported_prediction_risk_ub', 'supported_risk_interval_upper'),
        ('supported_prediction_gap_pp_lb', 'supported_gap_interval_lower_pp'),
        ('supported_prediction_gap_pp_ub', 'supported_gap_interval_upper_pp'),
        ('full_prediction_risk_lb', 'full_risk_interval_lower'),
        ('full_prediction_risk_ub', 'full_risk_interval_upper'),
        ('full_prediction_gap_pp_lb', 'full_gap_interval_lower_pp'),
        ('full_prediction_gap_pp_ub', 'full_gap_interval_upper_pp'),
    ):
        record(c_field, float(reference[independent]), float(primary[c_field]))
    for independent, c_field in (('calibration_first_utc', 'first_calibration_date_at_utc'),
                                 ('calibration_last_utc', 'last_calibration_date_at_utc')):
        record(c_field, reference[independent], primary[c_field])
    write_csv(destination, [row for row in sensitivity if row['record_type'] != 'reconciliation'] + entries)
    mismatches = [row['reconciliation_metric'] for row in entries if not row['reconciliation_match']]
    if mismatches:
        raise ValueError(f'Task C locked primary reconciliation differences: {mismatches}')
    print(f'Reconciled {len(entries)} fields to the Task C locked primary result')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--reference-only', action='store_true',
                       help='Write the independent reference before opening any Task C output.')
    modes.add_argument('--reconcile-c', type=Path, metavar='PRIMARY_CSV',
                       help='Compare Task C with the reference already written to sensitivity.csv.')
    args = parser.parse_args()
    destination = ROOT / 'results/sensitivity.csv'
    if args.reconcile_c:
        reconcile_c(destination, args.reconcile_c)
        return
    config = yaml.safe_load((ROOT / 'config/analysis.yml').read_text())
    manifest = json.loads((ROOT / config['task_b_input']).read_text())
    if (config['calendar']['timezone'] != 'UTC' or manifest['timezone'] != 'UTC'
            or manifest['schema_version'] != config['manifest_schema_version']
            or config['comparison_dates']['primary']['use_realized_volume_screen']):
        raise ValueError('Unexpected changes to locked Task B rules')
    cohort_path = ROOT / config['sources']['cohorts']['manifest_output']
    weeks = config['comparison_dates']['rolling_training']['lookback_weeks']
    with connect() as db:
        cohorts = load_cells(db, cohort_path, config, manifest, original=True)
    fits = fit_rolling(cohorts, weeks, config)
    reference = score_variant(cohorts, fits, weeks, 'locked_12w', config)
    if args.reference_only:
        write_csv(destination, reference + list(cell_audit_rows(cohorts, fits, 'locked_12w')))
        print(json.dumps(reference[-1], indent=2))
        print(f'Independent reference SHA-256: {sha256(destination)}')
        return
    output = full_analysis(config, manifest, cohort_path, cohorts, fits, reference)
    write_csv(destination, output)
    print(f'Wrote {len(output):,} sensitivity rows to {destination}')


if __name__ == '__main__':
    main()
