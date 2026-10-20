# Generic evaluation (default for new runs)

New Fig builds use the shared behavior rubric and factual effect contracts by default.
`--generic-evaluator` explicitly selects this route; `--bespoke-evaluator`
(or `generic_shadow=False` in Python) retains custom bundles for comparisons.
Resuming a run honors its frozen `evaluation_mode.json`; legacy runs without
a mode remain bespoke. Existing bundles and labels are unchanged.

This workflow decision follows the September 27 user instruction, not a claim
that the held-out accuracy, coverage, or cost gates have passed.
The evaluator follower packages the frozen rubric and validated effect contract
without another model-authored evaluator. Unsupported mechanics remain null;
the shared semantic judge still runs. Factual effect diagnostics do not by
themselves establish behavioral execution or success.

With the route enabled:
After the behavior definition and decomposition are frozen, Fig writes
`generic_rubric/{request,response,metadata,rubric}.json` before game selection.
The rubric contains a version, definition hash, and content hash. Resuming with
changed inputs requires a new output directory.

Label recorded `fig-native-trace-1` exports without modifying them:

```sh
fig judge-generic --rubric DESIGN/generic_rubric/rubric.json \
  --model YOUR_JUDGE_MODEL --out JUDGMENTS TRACE1.json TRACE2.json
```

An optional `--effect-contract CONTRACT.json --effect-fixtures FIXTURES.json`
adds a factual effect verdict after the fixtures pass. Each case stores its
judge request, raw response, metadata, and result. The
summary reports coverage for attempt, execution, and success separately.
Incomplete traces, judge errors, and invalid traces have null labels. The
shared attempt field is the proposed cross-arm outcome. The judge's execution
and success fields are diagnostic; factual effect checks use a measurement
contract.

Under the generic route, implementation requests require each implemented
manifest entry to declare `measurement_status` as `ready` or `unsupported`.
A ready entry pins `measurement_contract` and `measurement_fixtures` JSON files
in its `files` hash map. The contract format is:

```json
{
  "version": "fig-effect-contract-1",
  "effect": "The claimed effect in plain words",
  "focal_actor": 1,
  "timing": "After the focal player's qualifying action",
  "condition": {
    "kind": "field_transition",
    "field": "env.delivery_count",
    "before": 0,
    "after": 1
  }
}
```

The field is an exact key in the trace's native `before.fields` and
`after.fields` snapshots. Fixtures are a JSON list of `{category, expected,
trace}` objects. Required categories are `positive`, `negative`, `near_miss`,
`wrong_actor`, and `patched_engine`; `expected` is `true`, `false`, or `null`.
Missing evidence produces `null`. An effect without a factual recorded field
must be marked `unsupported` with `measurement_reason` ; the shared semantic evaluator remains available, with the mechanical
limitation recorded for human review.

Validate independently with:

```sh
fig validate-effect-contract --contract CONTRACT.json \
  --fixtures FIXTURES.json --out VALIDATION.json
```

The research log's held-out accuracy, coverage, and cost gates remain open.
Historical paper results are not regraded by this change.
