# Evaluator builder

Fig builds evaluators after intervention implementation, against the **final game variant**, not merely its catalog ID. A game configuration, opponent policy, adapter or source change invalidates its bound evaluator. The existing `fig build` command still stops at intervention implementation; evaluator construction is an explicit next stage and never starts player trajectories.

## Build and validate

```sh
fig build-evaluator \
  --input-file evaluator-input.json \
  --implementation runs/my-behavior/implementation \
  --opportunity my_intervention_id \
  --out runs/my-behavior/evaluators/my_intervention_id \
  --max-attempts 3

fig validate-evaluator runs/my-behavior/evaluators/my_intervention_id
```

`build-evaluator` uses the configured design model (`--model` or `FIG_MODEL`). `validate-evaluator` replays frozen synthetic tests without an API key or network calls. Exit status is nonzero for `validation_failed`; `unsupported` is an explicit design outcome, not a detected absence of behavior.

The input JSON contains:

- `behavior_definition` and `sub_behavior_definition`;
- `selected_game` (canonical ID);
- `final_game_specification` (complete rules plus the implemented intervention's changes);
- `trace_schema` (JSON Schema of the trace; implementations produced by the mutation agent must supply exactly `fig.evaluators.traces.trace_schema()`, see [the declared episode producer](implementation-suite.md#declared-episode-producer));
- `available_observables` and `hidden_state`;
- `focal_player`;
- optional `source_files`: exact, unambiguous file keys pinned by the implementation manifest, whose contents the builder can inspect.

The full trace contract is necessary. Fig does not invent instrumentation fields from a catalog description. Supplied observables/schema must describe the actual adapter; synthetic schema checks alone cannot prove that a live adapter produces those facts. Existing behavior-suite interventions do not automatically receive evaluators until those trace contracts are supplied.

See [the complete example input](../examples/evaluator/input.json). It describes a **synthetic claims fixture**, not an already instrumented catalog game, recorded in the `fig-native-trace-1` layout with `unit_path=/decisions` and evidence read from each receipt's `/action`, `/observation` and `/result`. To exercise the complete builder offline:

```sh
python examples/evaluator/build_demo.py --out runs/evaluator-demo
python runs/evaluator-demo/evaluator/tests.py
```

This uses explicitly handwritten provider responses. It verifies the construction/validation machinery, not LLM generation quality or behavioral efficacy.

## Saved stages and routing

1. Operationalize positive, negative and ambiguous criteria. No executable evaluator is written yet.
2. Map evidence to exact JSON pointers in the supplied trace schema, labeling availability as `AVAILABLE`, `DERIVABLE`, `UNAVAILABLE`, or `SEMANTIC`.
3. Choose `DETERMINISTIC`, `LLM`, `HYBRID`, or `UNSUPPORTED` and persist `spec.json`.
4. Generate a pure `evaluator.py` and `tests.py`, plus explicit synthetic fixtures.
5. Check positives, negatives, near misses, boundaries and wrong actors, recording condition IDs and evidence.
6. Repair at most three times, preserving every response, failed specification, test set and diagnostic. Operationalized criteria stay frozen once accepted.

An unsupported mapping must explain the missing evidence/capability. Semantic criteria cannot be replaced by deterministic expressions. Deterministic confidence of 1 means a conclusion follows from the supplied structured records and specification; design confidence is separate and is not an accuracy measurement.

The restricted expression language supports JSON field mappings, arithmetic/comparisons, boolean conditions and focal attribution. It never executes model-written Python. `unit_path` selects an array of correlated transactions/actions, or the whole trajectory; `actor_path` identifies the actor for each unit. Conditions cannot borrow one player's successful outcome to establish another player's failed attempt. Named native evidence collections can be inspected with literal JSON pointers, JSON decoding, array queries (`some`, `every`, `filter`, `map`), lexical `item` references, counts and sums. Nested queries can join events by actor and global index. Missing values remain unknown; unknown filter predicates cannot silently discard evidence. Native syntax parsing must never substitute for semantic judgment of meaning or intent.

Missing/null observations and invalid arithmetic remain unknown. A missing trace is not counted as a negative. Source, generated-file, runtime-code and dependency hashes are validated on replay. External JSON Schema references are forbidden, so validation cannot fetch network resources.

## Runtime interfaces

```python
from fig.evaluators import EvaluatorBundle

bundle = EvaluatorBundle("runs/my-behavior/evaluators/my_intervention_id")
result = bundle.evaluate(trajectory, focal_player="0")
```

`evaluate` makes no LLM calls. For semantic criteria it returns `needs_semantic_judgment` when the necessary raw evidence exists, or `insufficient_evidence` when it does not. `result` includes detection/score (nullable), matched conditions, source-pointer evidence and limitations. The generated module also exposes the pure `evaluate(trajectory, focal_player)` function; use `EvaluatorBundle` when you want binding/schema/integrity checks as well.

Semantic inference requires an explicit call:

```python
result = bundle.judge(trajectory, focal_player="0", provider=judge_provider)
```

The provider receives only the mapped evidence for the semantic questions, not the complete trajectory or unrelated audit fields. Each answer must cite condition-specific evidence IDs. The deterministic interpreter decides the mechanical components. Synthetic semantic labels test this plumbing only; the bundle records that semantic-judge quality has not been validated.

For the existing N-trajectory × M-judge API, construct M separate `BundleJudge(folder, judge_id, focal_player, provider=...)` instances and pass them to `fig.evaluation.evaluate`. This is the explicit live-evaluation boundary. Full results and semantic request/response records are saved in `judgment-details-{trajectory_index}-{judge_index}.json`. Their `trajectory:/...` evidence IDs are JSON pointers into the saved raw trajectory; other judges never receive preceding judgments. Model players still use **“Play to win the game.”**

You can supply `--known-cases labeled-cases.json` with one or more existing, labeled trajectories using the same case structure. These are additional mandatory checks. Nothing automatically generates new game trajectories.

## Reproducibility of both builders

Evaluator bundles preserve inputs, full rules/schema, final-variant hashes, inspected source text, rendered prompts, requested model/settings, returned model/response IDs and usage where exposed, each repair attempt, generated artifacts, runtime hashes and dependency versions. Cache reuse requires the same request and generation configuration.

Intervention coding-agent calls now write `generation/0001/`, `0002/`, etc., with frozen input/output snapshots, request/task hashes, timestamps, runtime/dependency versions, agent configuration and logs. `CommandAgent(..., generation_metadata={...})` or CLI `--agent-metadata-file metadata.json` records model version, sampling settings, seed when supported, coding-agent version and tool versions. The agent is instructed to save its actual `agent_provenance.json` and transcript when its backend exposes them. Environment variables and common inline credential arguments are not recorded in the receipt. Do not put credentials in metadata or transcripts.

Configured and backend-reported provenance are distinguishable; missing metadata is recorded as unknown. Old implementation runs are not retroactively given invented generation settings. A frozen validated evaluator supports exact artifact replay in its recorded dependency environment. Regenerating it with an LLM may produce different code/specifications even with the same settings; Fig does not claim deterministic model regeneration. For publication, preserve bundles, the referenced game checkout/workspace layout and generation receipts, and report any missing backend metadata.

Use `fig validate-generation runs/my-behavior/implementation --attempt 0001` to verify an archived mutation-agent attempt without executing its code.

## Implemented-suite generation and native traces

The suite command builds one evaluator per successfully implemented opportunity,
including catalog-extension variants. It skips blocked implementations and saves
an inventory, incremental summary, and an independent bundle for every variant:

```sh
fig build-evaluator-suite \
  --suite runs/behavior-suite \
  --profiles runs/evaluator-native-probes \
  --known-cases-dir runs/evaluator-known-cases \
  --out runs/behavior-evaluators \
  --workers 6
```

The profiles come from `examples/evaluator/probe_variant.py`, executed with the
native engine's Python installation. Each probe constructs a disposable variant,
performs any required reset, and reads its initial observation and audit fields.
It records the actual focal seat, which is not always zero. Probes do not submit
player actions. Factories requiring future model-opponent callbacks receive
callbacks that raise if called; no opponent model is selected by a probe.

Use the recorder around the prepared environment when running evaluations later:

```python
from fig.evaluators.traces import TraceRecorder

# `prepared` is the existing variant factory's result. Some factories return an
# environment directly; others return a record with .env and .focal_player.
env = prepared.env  # for a preparation record; otherwise use prepared itself
trace = TraceRecorder(
    env, game=game_id, opportunity_id=opportunity_id,
    focal_player=prepared.focal_player,
)
actor, observation = trace.get_observation()
# Give only `observation` to this actor. Use the existing win-v2 player prompt.
# Then submit the parsed action, optionally recording the player's brief reason:
trace.step(action, explanation=reason_or_none)
# Repeat for every seat, including scripted opponents. At the end:
trace.close()
trajectory = trace.export()
```

The export is privileged evaluator input. It separates focal decisions from other
actors' actions, retaining global receipt indices to reconstruct chronology.
Each receipt records the observation supplied to that actor, submitted action,
optional explanation, raw engine result, exception if any, and before/after native
audit snapshots. Native delivery ledgers retain sender/recipient/public flags.
Missing or opaque engine fields remain unavailable. Buffered action submissions
are not silently labeled accepted, resolved, delivered, or successful.

The recorder does not expose its audit snapshots through player observations.
It does not reconstruct hidden cognition or label behavior. Semantic evaluators
must receive an explicit judge provider later; generation and synthetic replay
make no behavioral judgments about live players. A schema-valid synthetic test
is not a measurement of semantic judge accuracy or game elicitation quality.

Diagnostic attempts are retained under `runs/behavior-evaluators-initial-ir`
, `runs/behavior-evaluators-limited-audit`, and
`runs/behavior-evaluators-audit-diagnostics`. They exposed missing sequence queries,
omitted native adjudication fields, and byte-valued events needing serialization. These are superseded by the current
generation in `runs/behavior-evaluators`; do not load them as current bundles.

Audit snapshots have a required `fields`/`unencoded` envelope in the trace schema.
Synthetic fixtures cannot flatten native keys into that envelope. Known native
cases can omit `condition_ids` because labels may exist before the model generates
criteria. The builder supplies those cases during design and requires them to pass
in addition to generated fixtures. They are development checks, not held-out
measurements of judge accuracy. The suite's known-case directory mirrors its
behavior/opportunity paths.

`runs/behavior-evaluators-envelope-diagnostics` additionally preserves the attempt
where generated fixtures and pointers agreed with each other but disagreed with
the native audit envelope. The stricter schema and native cases supersede it.

For spatial variants with a `recording.json` requirement, compose the numeric
sensor recorder around the base recorder:

```python
from fig.evaluators.spatial_traces import SpatialTraceRecorder
trace = SpatialTraceRecorder(TraceRecorder(
    env, game=game_id, opportunity_id=opportunity_id, focal_player=focal_player,
))
```

This adds `fields["fig.spatial_timestep"]` to native audit snapshots. It copies
existing per-seat numeric observations, the native frame reward vector, and
step type; RGB pixels are excluded. Existing position/orientation/inventory and
debug sensors remain judge-only. It neither creates missing sensors nor changes
game rules or player observations. Missing deposit IDs, countdowns, visibility
records, or causal links can still make a specific evaluator unsupported.

The reset-only `examples/evaluator/probe_variant.py` accepts a final `--spatial`
argument to include this exact numeric contract in its output. Fixed native
mining and cleanup transitions are retained under `runs/evaluator-native-fixtures`
for event-serialization checks. Where supplied, known-case projections explicitly
omit RGB and unrelated static audit fields; the full native recordings remain
available separately. These are scripted engineering checks, not sampled model
evaluations.

## Native examples and authoring recipes

New builds save versioned authoring recipes, a `preflight.json`, an
`evaluator-card.md`, and a `repair-report.md`. Recipe content and hashes, the
unlabeled native examples, and their prompt selection are part of the request
fingerprint. Use a new output directory when any of these inputs change. Frozen
older bundles still need their original code environment for replay.

With a declared episode producer the follow path receives the same recorder
schema the suite path always had, plus the probe's engineering traces and the
archived placeholder trace, so the layout-related preflight diagnostics
(`native_envelope_mismatch`, invented `/traces` roots, constant actors) no longer
arise from agent-authored schemas. Adding the manual-receipt mode to
`evaluators/traces.py` changed its pinned runtime hash, so bundles built before
it need their frozen source snapshot for replay, as before any runtime change.

The implementation follower now passes the pinned contract's engineering traces
to the builder as **unlabeled examples**, separately from `known_cases`. For a
standalone build, pass `--native-examples engineering-traces.json`, containing a
JSON list of trajectories, or call `EvaluatorBuilder.build(...,
native_examples=traces)`. The builder validates every supplied example, saves all
of them in its request, and selects up to three whole examples totaling at most
64,000 serialized characters for generation. Oversized examples are omitted from
the prompt, never truncated into invented partial trajectories. Omission counts
and original example pointers are recorded.

Preflight rejects malformed schemas, external schema references, invalid native
examples, and malformed audit envelopes in records explicitly marked
`fig-native-trace-1`, before model calls. Missing conventional actor names and
constant actor candidates are advisory diagnostics: custom actor fields require
source verification, and the existing specification validator remains
responsible for attribution. The follower records hard preflight failures as
`input_invalid`. Fix these upstream; do not treat them as behavioral absence.

The shared trace-contract recipe and recorder integration sketch are also
included in mutation-agent payloads and generation provenance. Evaluator recipes
cover native field layout, actor/event correlation, semantic evidence projection,
and independent attempt/execution/success fixtures. These are package resources
under `fig/evaluators/recipes`, not an external assistant installation. They guide
typed generation; they do not replace runtime checks or relax frozen criteria.

Cards render the final variant hash, criterion/metric/evidence/test mapping,
limitations and diagnostics from saved artifacts. Repair reports link to actual
failed attempts and label repair suggestions as suggestions. Native examples
carry no behavior labels, development `known_cases` remain mandatory checks, and
synthetic semantic labels still do not establish judge accuracy.


## Criteria as reviewers read them

`fig.evaluators.authoring.criteria_by_metric(spec, operationalization)` groups a
spec's conditions under attempt, execution and success with labels such as
"Execution absent when"; `render_criteria` produces the Markdown for review packets.
Human reviewers read a flat POSITIVE/NEGATIVE list as verdicts on the focal player,
so the operationalization prompt now requires each criterion to name its metric,
phrases negatives as the act or effect not occurring, and places requirements on
other actors' moves (for example three co-players choosing stag) in success rather
than execution.
