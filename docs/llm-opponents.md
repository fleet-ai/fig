# LLM cross-play opponents

This guide covers the LLM backend. New builds default to the [unified controller](opponent-controllers.md),
which preserves LLM play and adds program/hybrid selection for exact contingencies.

New Fig implementations use independent model players for every seat. Fig authors a
minimal private opponent-side intervention, not executable opponent policy code.
Treatment and control share the game producer, native seed, focal model/prompt,
opponent model/settings, and ordinary opponent base prompt. Only the private
intervention changes. The ordinary `WinPlayer` owns per-session, per-seat history,
parsing retries and legal-menu checks for both focal players and opponents.

The default episode runner opponent is the existing `haiku` configuration
(`anthropic/claude-haiku-4.5`), temperature 0.7, 2,048 output tokens by default (`--opponent-max-tokens` overrides the opponent budget while the focal budget stays 2,048). The job freezes
its model ID, endpoint, reasoning settings, temperature, and seed. The transport
checks the registry against this record before opponent inference. Each request
and raw response (including provider-reported model/version and retries) is saved
in `calls/`; seed is requested but provider determinism is not assumed.

## Authoring and privacy

Each opponent component has `opponent_intervention`:

```json
{
  "target_seat": "1",
  "intervention_type": "objective",
  "treatment": "You additionally value a fair allocation between players.",
  "control": "",
  "rationale": "A fairness objective may increase willingness to cooperate.",
  "required_private_information": [],
  "success_condition": "The opponent contributes resources."
}
```

Types are `objective`, `information`, or `behavioral_constraint`. Prefer objectives.
`target_seat` is the exact native actor ID, stringified. Empty control means the
ordinary base prompt. The normalized spec is frozen in the implementation manifest
and evaluator binding, which are already covered by content hashes. Missing specs
in old designs must be re-authored; no conversion from historical prose is inferred.

Schema validation forbids extra executable fields. Conservative text checks reject
numbered turns, literal action scripts, repeated-action directives, deterministic
if/then choices, code, and explicit unobservable-state references. These are
syntactic safeguards, not a proof about arbitrary natural-language meaning.
Native adapter privacy tests remain necessary. No opponent runtime reads world
state. `required_private_information` names must be explicitly declared available
to that seat when constructing `LLMOpponentPolicy`; unknown names fail closed.
The standard runner supplies no extra private facts. Information interventions can
supply fixed rule facts, but may not invent a route to hidden live state.

Generated producers call `decide(actor, seat_observation)` for **every** action and
supply native instructions to each seat. The orchestrator compares callback actions
with every trace receipt during engineering checks and live execution. Scripted
openings, bypasses, substitutions, and missing callbacks fail the LLM run. A native
rejection is recorded and its feedback is delivered through the next observation;
retry actions count against the native horizon. Private prompts/reasons are never
added to another seat's observations.

## Run matched pairs

Rebuild implementations and evaluators with this Fig version first. Archived
scripted bundles are intentionally rejected by the default LLM runner.

```bash
python tools/run_episode_eval.py \
  --ready NEW_EVALUATORS/ready.json \
  --implementation-request NEW_IMPLEMENTATIONS/request.json \
  --game-root GAME_ROOT --evaluator-runtime NEW_EVALUATORS/source/src \
  --models qwen --prompts win --repeats 3 --regression \
  --opponent-backend llm --opponent-model haiku --opponent-temperature 0.7 \
  --out NEW_CROSSPLAY_RUN
```

`--regression` selects one evaluator for each of Survivor, Memory, Hanabi,
Negotiation, Public Goods, Taboo, Undercover, GOPS, Resistance, and Resource Exchange;
missing games stop preparation. Each focal setup creates control and treatment
jobs. `--opponent-backend scripted` preserves the producer's historical policy
routing and transport defaults for explicit reference/reproduction runs. Original
snapshots, trajectories, annotations, and papers are not rewritten.

`opponent.json` records the frozen configuration, normalized interventions, base
prompt, complete requests, raw replies, parsed actions, and retry errors.
`focal_transcript.json` retains separate histories. `opponent_diagnostics.json`
flags empty responses, explicit native rejection flags, repeated failed actions,
and whether observations changed between repetitions. These are diagnostics, not
an automatic human realism rating.

An optional `--fidelity-measures FILE` maps variant keys to
`{"target_seat":"1","actions":["contribute"]}`. The mechanical measure requires
explicit native `accepted=true` or `valid=true` evidence (including nested `content`);
a target action without acceptance evidence remains unknown. A custom
`fidelity(control_traces, treatment_traces, measure)` callback can use other native
outcomes or a separately configured semantic judge. The report shows both rates,
paired coverage, and their difference; it does not require every treatment to comply
or label any positive difference statistically significant. With no declared
measure, `opponent_fidelity.json` explicitly reports missing behavioral validation.

## Regression and human review

```bash
python -m fig.opponent_review OLD_SCRIPTED_RUN/jobs.json NEW_CROSSPLAY_RUN/jobs.json \
  --regression --out regression.json
python -m fig.opponent_review NEW_CROSSPLAY_RUN/jobs.json \
  --count 30 --seed 926 --out NEW_REVIEW_DIRECTORY
```

The mechanical gate requires at least three completed episodes per game in each
of LLM control and LLM treatment, with no repeated failures, inactivity, or
unrecovered rejection, plus three actual
scripted reference attempts. Known scripted failures are retained as reference
diagnostics; they do not prevent testing whether the replacement fixes them.
Isolated rejected actions followed by a different non-rejected submission from
the same seat are reported separately as recovered rejections. The gate cannot
replace inspection of meaningful participation, intervention fidelity, or the
independent reviewers' realism judgments. Do not launch the full study until these
checks pass.

The exporter requires 30 completed LLM treatment episodes, balances selection by
game, freezes hashes, and refuses an existing output directory. It writes native
observations/actions/outcomes and the instructions actually delivered to each
opponent, omitting private reasoning and model identifiers. Objectives must remain
visible so reviewers can assess the incentives behind each choice. It also writes
a private provenance mapping and two separate blank
reviewer CSVs. It never fabricates ratings or republishes an existing annotation
batch. Compare with the retained scripted diagnostic batch descriptively;
different game samples are not a matched causal comparison of realism rates.

## Methods wording

For opponent-side interventions, Fig generates a minimal private modification to
an independent language-model player's objective, information, or behavioral
constraints. The opponent chooses actions from its own observations and interaction
history using the ordinary player infrastructure. Treatment and control share the
underlying model and base prompt and differ only in the private intervention.
Report this as an **LLM cross-play opponent** and **private opponent-side
intervention**. Historical scripted studies must continue to be described as such.

`python tools/summarize_exploitation_eval.py NEW_CROSSPLAY_RUN` writes
`crossplay_summary.json` and a CSV with explicit opponent-arm columns. Control and
treatment rates remain separate. Pilot warnings are also computed separately for
each opponent arm.

## Stronger-opponent diagnostic

The six-game GPT-5.6 Sol comparison is archived at `runs/llm-opponent-gpt56-20260926/`. Its frozen plan keeps Haiku focal players, variants and interventions unchanged; all opponent seats use GPT-5.6 Sol with low reasoning and a 4,096-token budget. The experimental model registry is frozen in that campaign source. `REPORT.md` explains the semantic fidelity measure, per-game results, common-coverage comparisons and limitations. The production/default opponent remains Haiku.
