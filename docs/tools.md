# Research tools

Run these scripts from an installed source checkout with `python tools/NAME.py --help`.
They also ship in the source archive; they are not installed as wheel commands.

| Scripts | Purpose and inputs |
| --- | --- |
| `run_episode_eval.py` | Evaluate implemented episode interfaces with frozen evaluator bundles; supply explicit run paths. |
| `run_exploitation_eval.py`, `run_scaled_eval.py` | Historical campaign runners. Defaults refer to archived `runs/` trees that are not distributed. Adapt campaign inputs before use. |
| `rejudge_eval.py`, `summarize_exploitation_eval.py` | Rejudge or summarize existing evaluation outputs. |
| `run_generation_study.py`, `summarize_generation_sources.py` | Construct and summarize generated-game studies with explicit source runs and catalogs. |
| `build_balanced_opponent_calibration.py`, `prepare_balanced_opponent_adapters.py`, `run_balanced_opponent_calibration.py`, `review_balanced_opponent_calibration.py` | Prepare, certify, execute, and review the archived six-behavior calibration protocol. Requires the frozen inventory and matching native catalog. |
| `run_hybrid_pilot.py`, `review_hybrid_pilot.py` | Run and inspect opponent-controller pilots. |
| `poc_response.py`, `poc_opponents.py`, `scaled_action_codec.py`, `evaluator_recipe_pilot.py` | Shared parsing, opponent, and evaluator utilities. |

Native runners default to the current Python interpreter. Set `FIG_NATIVE_PYTHON`
and, where applicable, `FIG_MELTINGPOT_PYTHON` to interpreters with the required engine
packages. `run_generation_study.py` accepts `--check-python`.

Credentials come from environment variables. Historical runners can optionally
read a `KEY=VALUE` file only when `FIG_ENV_FILE` is explicitly set; existing
environment values take precedence. No personal environment file is loaded by default.
Model panels and endpoint settings in research runners describe the original
experiments; configure them for your provider before starting paid calls.

Frozen catalog descriptions and reviewed request templates retain historical
runtime paths as provenance. They are not portable engine installations. The
calibration preparation script replaces the game root with its explicit
`--game-root` argument and requires matching source hashes.
