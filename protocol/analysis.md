# Fingerhut dispatch · causal analysis protocol

Locked for Tasks C and D. Task B used `audit/cohort_manifest.json` (schema version 1) for the calendar, field definitions, time boundaries, and audit checkpoints. `config/analysis.yml` encodes the rules below. Task C fits the outcome regression and runs the backtests.

## 1. Estimand and frozen cohort

Freeze the 278,485 eligible episodes at **07:00 UTC on February 1, 2022**. The dispatch policy runs the selective mass dispatch as implemented. The cancellation policy cancels that dispatch while routine promotion targeting continues. Baseline history and eligibility are frozen before either policy operates. Later promotions, engagement, and shipment unfold under each policy, including any cohort-wide fulfillment effects.

For each frozen episode, let `Y(policy)` indicate a same-episode `order_shipped` in the half-open interval [February 1 07:00, February 8 07:00) UTC under the indicated policy. The estimand in percentage points is

```text
100 × [mean over the 278,485 episodes of Y(dispatch)
     − mean over the 278,485 episodes of Y(cancel, routine targeting)]
```

Include nonrecipients and episodes with no return. This is a policy effect on the fixed population. `issued_in_index_hour` describes individual same-episode `promotion_created` in [cutoff, cutoff + 1 hour), and can include routine issuance. It is downstream of the policy and selective targeting. The audit records 230,993 issued episodes and 1,958 shipped episodes, for an observed shipment risk of 0.70309%. The 41,321 episodes with no observed same-episode activity during follow-up are in the factual denominator.

Use A’s four-column cohort key `(index_at_utc, customer_id, account_id, episode_start_at_utc)`. A groups ties within customer-account pairs. The first pair timestamp starts an episode, as does any timestamp at least 60 elapsed days after the previous pair timestamp or the first strictly later timestamp after shipment. A shipment and any tied events remain in the episode being closed unless that timestamp begins a new episode after a 60-day gap. At a cutoff the episode must have started strictly earlier, have no shipment strictly before the cutoff, and have its last pre-cutoff activity strictly between cutoff minus 60 days and cutoff. All logged event types count as activity, and baseline values use only strictly earlier events from that episode. Some observed starts near the extract boundary may be left-censored. Use recorded UTC timestamps in the main analysis.

Read the binary outcome from `shipped_within_7d`. A complete window with no qualifying shipment has outcome zero. An incomplete window has a null outcome, with maturity checked using `followup_complete` and the elapsed seven-day endpoint. The manifest verifies complete windows for all 57 candidate dates. No follow-up field enters eligibility or baseline adjustment, including `observed_same_episode_activity_7d`, `issued_in_index_hour`, and `shipment_at_utc`.

## 2. Comparison-date rule

**Primary historical date admission.** The fixed roster is the 57 Tuesdays at 07:00 UTC from January 5, 2021 through February 1, 2022, inclusive. Keep February 1 as the factual dispatch target. Each of the 56 earlier Tuesdays qualifies as a historical candidate when its frozen cohort is present and nonempty, based on information available at its own index. All 56 have cohorts in the manifest. This admission rule uses the calendar and pre-cutoff eligibility. The manifest has realized promotion volume and provides no advance dispatch schedule, so ordinary-targeting status is unverified at the cutoff. Even the realized index-hour volume becomes available after that cutoff. Use every date meeting the primary rule without a realized-volume screen.

**Historical benchmark.** The forecast estimates the shipment risk expected from historical practice after standardization to the target baseline mix. To interpret it as February 1 risk under cancellation with routine targeting, the historical conditional shipment risks used by the regression must transport to that policy on February 1 within the supported baseline cells. In particular, any extra dispatches in the included history must have negligible influence on that benchmark and February 1 demand and fulfillment conditions under cancellation must yield comparable conditional risks. Consistency links the observed February 1 outcome to the dispatch as implemented. The transport assumption and overlap are separate requirements.

**Retrospective replication and sensitivity.** For each historical cutoff, use the full-log `promotion_hours.parquet` and all 168 UTC hours with `hour_start_at_utc` in [cutoff, cutoff + 7 days). Require unique complete hours with populated counts. If any hour has `distinct_pair_recipients` ≥ 1,000, exclude the historical date. Missing or incomplete hour data make the date unclassifiable and ineligible for this variant. Apply the same historical donor exclusion at every forecast origin and use the same screen for the historical dates scored in the retrospective placebo sample. Retain the designated February 1 factual target. Label the results retrospective because the screen uses realized follow-up volume, can select on the post-index process, and cannot establish what was scheduled. Show the primary result on the same scored historical dates when comparing retrospective and primary placebo errors.

## 3. Estimator for Task C

### Rolling training and placebos

For each forecast cutoff, consider the 12 fixed weekly slots in [cutoff − 84 elapsed days, cutoff), limited to the manifest calendar. For February 1 these are November 9, 2021 through January 25, 2022 at 07:00 UTC. Apply the chosen date rule and use a donor date only when A’s outcome labels are complete for its frozen cohort and its seven-day follow-up ends at or before the forecast cutoff. An adjacent Tuesday qualifies on maturity because the earlier outcome window excludes the shared endpoint. A missing, screened, empty, or incomplete date consumes its slot. Record its reason and stop at the original lower boundary. An early origin may use the available slots if it has at least **eight** usable training dates. With fewer, emit no forecast and report the training-date count.

At each earlier Tuesday, construct the forecast for its own frozen cohort using only the donors its own cutoff permits. Its observed outcome is used for scoring after its seven-day follow-up matures. The first primary placebo with enough calendar slots is March 2, 2021. Use the same lookback, date admission, maturity, and support logic at every cutoff. Record eligible slots, actual training dates, cohort counts, support, and the reason for each unavailable result. Use February 1’s follow-up only for its observed factual risk and gap.

### Outcome regression and standardization

Cross-classify rows by the four baseline variables below. Validate the categories and that age and recency are finite, age is positive, and 0 < recency < 60 days with recency ≤ age. An invalid or missing baseline value is a validation failure.

| Manifest field | Locked levels or bins |
| --- | --- |
| `prior_order` | False, true |
| `highest_stage` | 0, 1, 2, 3, 4, 5 as separate levels |
| `episode_age_days` | [0, 7), [7, 30), [30, 60), [60, 120), [120, ∞) |
| `activity_recency_days` | [0, 1), [1, 7), [7, 30), [30, 60) |

For each cell and usable training date, compute the arithmetic mean of `shipped_within_7d` over its episodes. A date contributes to a cell if that date has at least **20** episodes in the cell. A target cell is supported when at least **four** usable training dates contribute. Its predicted risk is the unweighted mean of the qualifying date-specific risks. This is a saturated cell outcome regression with equal weights for contributing calendar dates within each cell. Equal weighting limits the influence of large cohort dates, and the support rule keeps a cell forecast from relying on a single week or a handful of episodes. Supported cells may use different donor dates. Record the contributing dates and counts by cell. Use no predictors beyond the four listed variables and no target outcomes in fitting.

For each target, average cell risks weighted by frozen target episode counts. If there is any unsupported mass, compute that average over supported target episodes, and compare it with the observed risk on the same supported episodes. Report the full observed cohort risk, the supported estimate and gap, and the excluded count and fraction of the full cohort, including observed risk among excluded episodes when present. If support is empty, the supported forecast and gap are unavailable. If a diagnostic target is empty, report no target forecast.

For the full target, let `m` be its unsupported fraction, `q` the predicted risk on supported episodes, and `p` its full observed risk. If `m = 0`, report the forecast `q` and gap `100 × (p − q)`. If `m > 0`, the forecast risk is bounded by `[(1 − m) × q, (1 − m) × q + m]`, assigning unsupported risk its logical range of zero to one. Subtract the upper and lower endpoints from `p`, in that order, and multiply by 100 for the full-target gap bounds. With zero support, the full risk bounds are [0, 1], and no supported interval is available. Any supported point gap refers to the supported subpopulation. The full-cohort causal interpretation also requires the transport assumption in Section 2.

### Calendar-level prediction uncertainty

At each origin, collect one signed error per earlier, scored placebo by subtracting forecast supported risk from observed supported risk. Use the same lookback, date screen, timestamp convention, and subgroup as the forecast being calibrated. Require the placebo to have all nominal lookback slots within the manifest grid and require its seven-day outcome to have matured by the current forecast cutoff. The slots can still contain unusable donors. Give each calibration date equal weight. Report the count and date range.

With at least **20** calibration dates, add the 2.5th and 97.5th empirical percentiles of the signed errors to the supported risk forecast using linear interpolation (type 7). Clip both risk endpoints to [0, 1]. Convert a risk interval `[L, U]` into an observed-minus-forecast gap interval by subtracting `U` and then `L` from the appropriate observed risk and multiplying by 100. For the full target with unsupported mass, use risk endpoints `(1 − m) × L` and `(1 − m) × U + m` before converting to a gap. With fewer calibration dates, report the point forecast or support bounds as applicable and flag the calibrated interval as unavailable.

This nominal 95% historical prediction interval describes calendar-level forecast errors. Neighboring dates can share episodes and training windows, so the empirical percentiles carry no exact coverage guarantee. Use the calendar date as the uncertainty unit. An episode-level sampling interval would miss calendar forecast error.

## 4. Figure 1 and bias paths

Figure 1 is `figures/fig1_dag.pdf`. Scheduling precedes the dispatch policy at the cutoff. The policy affects individual index-hour issuance and can affect the subsequent process of engagement and later promotions. Baseline journey history and unmeasured customer intent can each affect individual issuance, that subsequent process, and shipment. Calendar demand or fulfillment conditions can influence both scheduling and shipment. The engagement node represents the portion of the follow-up process occurring before shipment.

Standardization reduces baseline composition differences between historical and target episodes, such as different shares of episodes with a prior order, and adjusts only for the recorded journey variables. The calendar path from dispatch policy back through scheduling and calendar conditions to shipment remains open. Calendar shocks can move shipment risks even when two cohorts have the same measured baseline mix. Unmeasured intent can also differ across dates and confound an individual issuance contrast.

Selecting clickers would condition on post-dispatch engagement, a mediator, and can open the collider path `issuance → engagement ← intent → shipment`. Selecting February 11 recipients would condition on a later targeting decision after the seven-day outcome window. The February 1 policy, interim customer behavior, and already-realized shipment can influence later targeting or eligibility, so that recipient subset can have selected outcome risks. The dispatch and cancellation risks both use the original frozen cohort.

## 5. Checks for Task D

### 12 versus 26 weeks

Change the lookback width to 26 weeks and keep the primary date rule, the eight-date minimum, and the same estimator and support thresholds. Calibrate each width using residuals from its own backtests. The first February 1 donor slot becomes August 3, 2021 at 07:00 UTC. Compare the two February 1 forecasts and pair historical errors on origins with both forecasts and all 26 calendar slots within the manifest grid, starting July 6, 2021. Show each window’s support mass and recompute paired forecast gaps or errors over the intersection of the two supported target sets, using each model’s own cell risks. Report the intersection’s mass and mark paired estimates unavailable if it is empty.

### Pre-dispatch demand

For February 1 and the primary 12-week donor dates, use all log events in [cutoff − 7 days, cutoff). Separately count distinct customer-account and UTC timestamp bundles with any shopping event from `event_mapping.shopping` or any order event from `stage_codes["3"].event_names`. Within each family a tied bundle contributes once. For each metric show the raw count and count per 1,000 distinct pairs with any log event in that window. Compare the February 1 values with the equal-date mean and their ascending ranks among the references plus February 1, showing the occupied rank range for ties. This is a demand diagnostic available before dispatch.

### Advanced-stage fulfillment benchmark

Freeze the subgroup `prior_order = true` and `highest_stage` in {4, 5} at each origin. Codes 4 and 5 denote activation and downpayment. Reuse the main 12-week donor dates and fitted cell risks, standardize to the subgroup’s baseline mix, and report eligible episode count, issuance and shipment risks, forecast, gap, support, and subgroup-specific placebo calibration. Show the same results for all prior-order episodes as a parent reference. The manifest documents 8,911 February 1 prior-order episodes, 260 issued and 1,033 shipped. The preliminary audit’s exact advanced-stage filter is unavailable in the manifest, so {4, 5} among prior-order episodes is this protocol’s operational definition. Treat the check as audit-informed. The subgroup can have some issuance and can share fulfillment conditions with the broader cohort.

### Noon-shipment sensitivity

All 322,949 recorded shipment timestamps are at UTC midnight. Move each raw `order_shipped` timestamp to 12:00 UTC on its original date before grouping ties, ordering events, and rebuilding episodes. Keep other event timestamps, source coverage, and all index cutoffs fixed. Recompute episode starts and closures, frozen eligibility, baseline fields, issuance labels, and seven-day outcomes for every cutoff. Rerun the primary forecast, backtests, support, and prediction calibration on those rebuilt cohorts. Midnight shipment on February 1 can move from before the cutoff to within follow-up, while midnight shipment on February 8 can move past the right endpoint. Compare eligible counts, pair membership changes at each cutoff, observed risks, forecasts, gaps, and unsupported target mass. The noon convention probes timestamp sensitivity.

## 6. Manifest field map

| Protocol use | Mapping in A’s manifest |
| --- | --- |
| Cutoff roster, coverage, and checkpoints | `index_calendar`, `source_coverage`, `denominators_by_index`, `february_1_checkpoints.observed` |
| Episode identity and pre-index boundary | `outputs["data/derived/cohorts.parquet"].key` and `fields.last_activity_at_utc`, plus `boundary_rules.event_time`, `pair_and_ties`, `episode`, `eligibility`, and `baseline` |
| Adjustment and advanced-stage subgroup | Cohort fields `prior_order`, `highest_stage`, `episode_age_days`, and `activity_recency_days`, with codes in `stage_codes` |
| Factual outcome and maturity | Cohort fields `shipped_within_7d`, `shipment_at_utc`, and `followup_complete`, plus `boundary_rules.shipment` and `coverage` |
| Descriptive issuance and follow-up audit | Cohort fields `issued_in_index_hour`, `first_index_hour_promotion_at_utc`, `index_hour_complete`, and `observed_same_episode_activity_7d`, plus `boundary_rules.issuance` |
| Retrospective classification | `outputs["data/derived/promotion_hours.parquet"].fields` for `hour_start_at_utc`, `distinct_pair_recipients`, and `hour_complete`, plus `boundary_rules.promotion_hours` |
| Prior-order reference | `table1` and the schema of `outputs["results/table1_cohort.csv"]` for `stratum`, `eligible_episodes`, `issued_episodes`, and `shipped_episodes` |
| Raw-event checks | `sources.event_export` and A’s UTC and pair bundling rules. Use the manifest’s observed `event_name` mapping for `event_mapping.shopping`, `stage_codes["3"].event_names`, and `event_mapping.shipment`. Midnight audit counts are in `source_coverage`. |
