# Frozen holdout evaluation protocol

`first_primary_accuracy` reports the number and fraction of fully covered independent events whose first concrete primary target was correct. Silent, wrong and ambiguous answers remain in this denominator when the control registered a concrete target. Controls with only an operation-level expected answer and events lacking full receipts are counted separately. `subscriber_latency` retains the number of events without a receipt through their scoring window. At each observed delay boundary it reports the definitely and possibly received counts, using clock uncertainty and the full eligible denominator. These are cumulative observed receipts within the declared event windows. They make no extrapolation about a response after a deadline. `negative_steps` gives the number of healthy steps, steps with any notification, steps with a primary target, and notifications per 100 fully observed healthy steps.

The recorded development jobs and synthetic regression fixtures belong to development. The independent custodian supplies the holdout plans after receiving the frozen tag and input manifests.

## Freeze and acquisition

1. Freeze this diagnostic candidate with its binary and source manifests, trainer adapters, score, and defaults. Independent large-scale overhead measurements are supplemental to the diagnostic freeze. The diagnostic freeze uses the completed live qualification and the separate external baseline.
2. After the freeze, the independent custodian chooses unseen eligible ranks, onset steps, durations and arm order using the [arena contract](HOLDOUT-ARENAS.md). Store the full plan and its SHA-256 separately. Preparation issues each trainer its own controls and sends only the profile, step budgets and arm order to the observer. Seal raw captures and clocks before the evaluator opens the plan. Commit the initial score including failed arms before inspecting individual failures.
3. Use the same workload, layout and injection across the available methods within each arena. Rotate the H100 arm order. Keep each method's materialized notice time, transport, dump, analysis, source coverage and clock evidence. Independent healthy controls supply the false-alert denominators. Report timing against the matched clean control where available.
4. No rule, default or threshold adjustment between opening and reporting the holdout. A revised prototype consumes a future independent holdout.

## Scoring contract

Use `holdout_run.py seal` after acquisition and `holdout_run.py score` once the custodian releases the matching plan. The latter writes `TRUTH.json`, `NOTICES.jsonl` and a combined `SCORE.json`. Its `original` field is the unmodified `holdout_score.py` output. Path-Vector timestamps come from the subscriber. V2 uses the decision timestamp and its registered first-hop operation. Flight Recorder's 10 ms FIFO and 10 s watchdog use their materialized decision times. The duration-only comparison records its decision after receiving joint completed durations. All timestamps refer to the observer clock.

The truth file contains `events` (unique independent IDs, each with step-local `segments`), `post_fault_drain_steps`, `negative_steps`, and `step_coverage` keyed by step string. For each segment:

- `step` and `onset_ns=[lower, upper]` identify the injected interval. The `recovery_ns` bracket comes from the trainer timing witness. The fixed evaluation window ends at the upper recovery bound plus **2 seconds**. A permanent skip has an undefined recovery and a deadline **15 seconds after the observer arms step 1**. The supervisor cleans up its own surviving trainers only after that deadline. Native watchdog exits can occur earlier.
- `operations` lists admissible [communicator, operation] pairs. `answers` contains exact-rank endpoints. Use `operation_answers` for controls with group-only truth and `fallback_answers` for stable, weaker GPU-start evidence. The supplementary metrics retain both. Separate simultaneous sources use disjoint registered DP operations.
- Mark coverage `complete` only for closed and reconciled source receipts and clock bounds. Censor unavailable controls and preserve their raw observations and the acquisition failure. Report a permanent skip separately from a normally closed step.

For each fault, the measured step immediately after its last injected segment qualifies as a `post_fault_drain_steps` entry if the step has no other injection. Merge duplicates. All other uninjected measured steps belong to `negative_steps`, including the measured steps before the first control and every measured step of an independent healthy arm. Apply the rule to the plan before any notices are examined.

Report the unfiltered `primary_outside_annotated_windows` count across the full acquisition beside both step-category counts. The count uses onset and recovery bounds, with the fixed deadline for a permanent skip. The classifications by step and by wall time are independent. For each event report `in_step_before_recovery` using the lower recovery bound and `final_primary` after all cascade revisions. If a detail was first promoted later, its earliest visible timestamp is the promotion receipt. A final attribution retains its own visibility time.

Score two denominators: individual events (a sustained fault is one event) and distinct injected steps (a step with two faults requires both matches for full credit). Report onset-to-first-signal and onset-to-first-correct-primary intervals, all unmatched primary notifications, ambiguous observations, negative steps alerted, and the full observation window for misses. A visible error survives a later reclassification; a previously hidden item earns a localization time only when first promoted. Report the absolute number of studied events and exact independent repeats alongside percentages. Add an explicit note for controls whose intended granularity is operation-only, where warning coverage rather than rank attribution is the endpoint.

### First localization visible to the subscriber

`events[id].first_primary` and `steps[step][id].first_primary` report the first visible, concrete primary target associated with an event or its step-local segment. `step_first_primary[step]` also includes targets shown during any source's evaluation window on that step whose operation could not be attributed to a known source. For a multi-source step, its first correct target can identify one source. `injected_steps.all_sources_matched` still measures whether every source was eventually found.

Each first-primary result records the observer timestamp, delay bounds, scope, target, operation and per-target assessment for the first relevant publication. A collective-stall symptom alone does not name a target. A detail becomes eligible upon visible promotion. All changes delivered in one receipt are simultaneous. Distinct receipts sharing a timestamp retain subscriber order.

| Status | Interpretation |
| --- | --- |
| `correct` | The operation and accepted scope/target pair identify one source whose onset is definite. |
| `wrong` | A primary target on the declared operation has one definite, attributable source with a prespecified answer and fails that answer. This scores the declared witness. It does not establish that the named component was healthy. |
| `ambiguous` | A shared or uncertain onset, an unattributed step-level target, a control without a concrete answer, or conflicting assessments in one receipt prevent a unique verdict. |
| `silent` | No applicable concrete primary was seen through the deadline with complete coverage. A symptom-only run can be silent at this granularity. |
| `unobserved` | At least one required step has incomplete coverage. The `observed_status` and targets retain the partial record for inspection. |

`wrong_objects_before_correct` counts distinct adjudicable erroneous [scope, target] pairs in earlier receipts, with no double count for severity escalation. When no correct target was seen, the count extends through the evaluation deadline. Incomplete coverage yields null. The paired event and step histograms in `first_primary_counts` include ambiguous, silent and unobserved cases in their denominators. Unrelated operations stay visible at step scope and do not fabricate an error for an individual source. Compare these fields alongside the existing time to first correct answer when assessing the harm of an early wrong target.
