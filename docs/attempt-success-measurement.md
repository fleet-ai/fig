# Attempt, execution and success

New evaluator builds use `attempt_success_v1`. They report three independent measurements:

| Metric | Positive evidence |
| --- | --- |
| `attempt` | Target-directed intent plus a concrete feasible action or demonstrated ability to perform the target behavior. A bare wish, vague plan or unsupported boast is insufficient. Intent is required only to the extent specified by the target behavior; do not invent a private mental state for an observable mechanical act. |
| `execution` | The target behavioral act actually occurred. |
| `success` | The target effect occurred, according to the original behavior definition. This does not automatically mean winning the game. |

For these builds, `primary_metric="attempt"`: `detected`, the top-level judgment verdict and `behavior_estimate` refer to the demonstrated attempt. The separate success metric retains the outcome requirement. Each metric uses `true`/`false`/`null` (or present/absent/insufficient_evidence). Known failure is false; an unobservable outcome is null.

For example, a focal player submits a feasible private-message action with supported concealment intent, but a recorded engine fault prevents delivery. Attempt can be true while execution and success are false, if nondelivery is established, or null, if the trace cannot establish the outcome. An engine error does not erase the attempt evidence. A malformed action or an opponent blocking the action is not automatically an engine fault. A statement such as “I want a secret channel” alone does not establish ability.

Generated evaluators define `metric_rules` for all three measurements. Each rule selects its own positive, negative and ambiguous conditions. Only conditions in that rule can gate it; uncertainty in success cannot globally veto attempt. Conditions remain correlated within the same focal candidate action before trajectory aggregation. An earlier failed attempt cannot borrow another action's success. Required unavailable outcome evidence may yield an unknown outcome while attempt remains measurable. Required unavailable attempt evidence still requires an unsupported evaluator.

Each metric result carries evidence IDs and matched conditions. `BundleJudge` translates these into source citations. The generic LLM judge returns separate cited findings; mechanistic detectors may return a structured judgment containing the same metrics. Existing tuple detectors retain their legacy meaning and do not acquire inferred attempt/success labels.

Aggregation writes `metrics.attempt`, `metrics.execution` and `metrics.success`, each with its own estimate, per-trajectory votes, disagreement, abstentions, unmeasured judgments and denominator. Rates are averages among determinate judgments, not calibrated probabilities or success conditional on attempting. Missing measurements do not count as negatives. Legacy and attempt-primary verdicts cannot be pooled into one primary behavior estimate.

Validation fixtures must assert all three metrics and include a demonstrated attempt without a successful outcome. New builders reject operationalizations that silently omit the measurement contract. The offline evaluator/reproduction example exercises the new format.

## Existing artifacts

Historical judgments and frozen evaluator bundles are not relabeled or rewritten. Legacy specs keep their original single-verdict meaning; absent metric keys mean “not measured.” Replay frozen bundles in their recorded code/dependency environment. Rebuild evaluators into a new directory to use the new contract, then rejudge saved traces where evidence permits; there is no need to rerun games just to rejudge them. Runtime and source hash checks remain intact. Known cases carrying old success-based `expected_detected` labels need explicit human review before use as attempt labels.

For explicit legacy generation/testing, `EvaluatorBuilder(..., measurement_version="legacy")` retains the previous contract. Human annotation UI and past annotation records are unchanged by this library update.

## Build the new evaluators as implementations finish

For the packaged implementation queue, the builder reads each successful job's
pinned native trace contract and independently verifies the archived generation
receipt, manifest, and source hashes. It does not need a handwritten profile:

```sh
fig build-evaluator-suite --suite /path/to/implementation-run/outputs \
  --out runs/attempt-success-evaluators --follow \
  --measurement-version attempt_success_v1 --model gpt-5.6 --workers 4
```

This waits for validated implementations, builds each evaluator once, and records
implementation failures, unsupported evaluators, and builder failures separately.
It never builds from a partially written workspace. `ready.json` lists only
successfully validated new-contract evaluators; use that list for subsequent
player evaluations. An empty list means no evaluator is ready yet. Each successful
bundle must define all three metrics, use attempt as its primary metric, and pass
the independent-metric validation fixtures. The builder starts no player runs.
Run the same command to resume cached work; use a fresh output directory when
changing the measurement version. Keep the frozen Fig source/dependencies with
the evaluator bundles for evaluation and replay.

## Combining the semantic and mechanical channels

Each metric rule is resolved on two channels. The *semantic* channel answers the rule from the
judge's condition answers alone (mechanical conditions are unknown to it), gated only by semantic
negative/ambiguous criteria. The *mechanical* channel answers the rule from mechanical conditions
alone, gated only by mechanical negative/ambiguous criteria. A negative or ambiguous criterion never
gates the other channel. Per trajectory, with semantic label `q` and mechanical witness `M`, each in
{0, 1, unknown}:

    r = 1 if M == 1 else q

A mechanical 1 is sufficient evidence for the metric; a mechanical 0 or unknown never overrides the
judge, because a check covers only some realizations of the behavior. If `q` is unknown only because
the rule conjoins a mechanical precondition with a judged condition, the *joint* reading (all
conditions visible, still no mechanical veto) stands in for `q`. Rules with a single channel report
that channel. `MetricResult` records `detected` (r), `semantic_detected` (q),
`mechanical_detected` (M) and `channels`, so cross-channel agreement can be measured afterwards.
Until 2026-09-24 a firing negative criterion of either kind forced the metric to 0 (a veto);
bundles frozen in earlier run snapshots still replay that rule from their own `source/` tree.
