# Reproducing both builder agents

`fig reproduce` runs behavior decomposition, catalog classification, intervention
selection, the bundled mutation agent, engineering validation, native contract
extraction, and the evaluator builder. It stops before model-player evaluation.
It requires neither an interactive coding application nor a user-written agent.

## First runnable example

The example is a small, distributable claims engine, **not** a substitute for the
184-game catalog or a claim of benchmark efficacy. It has an enforced-cap baseline
and an existing configuration switch. The mutation agent must read this source,
prepare a treatment, and write engineering tests and a native trace probe.

From a release source archive, with Python 3.12:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements-reproduction.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation .
```

For a live generation, configure `OPENAI_API_KEY` in the caller's environment and
edit `examples/reproduction/live.json` to select the three builder models. The
existing provider also accepts SDK endpoint configuration through its environment.
Never put credentials in the manifest. Run in a disposable local environment:

```sh
.venv/bin/fig reproduce examples/reproduction/live.json \
  --out runs/fresh-live --execution local
```

Local execution runs generated code with the caller's filesystem permissions;
it is a development backend, **not** an isolation boundary. Check subprocesses
receive a minimal environment without inherited model credentials. For isolated
checks, build an image containing Fig and the selected engine dependencies:

```sh
docker build -f examples/reproduction/Dockerfile -t fig-check .
docker image inspect fig-check --format '{{.Id}}'
```

Pass that immutable `sha256:...` image ID:

```sh
.venv/bin/fig reproduce examples/reproduction/live.json \
  --out runs/fresh-container --image sha256:YOUR_IMAGE_ID
```

Docker checks have no network, a read-only catalog and root filesystem, a writable
implementation workspace and temporary directory, no capabilities, and bounded
memory/process/CPU resources. Build native dependencies into the image in advance;
generated checks do not install packages. The example Dockerfile contains only
the portable fixture dependencies. It does **not** install all 184 native engines.
For publication, pin the base-image digest and publish the resulting image digest.
Docker is optional for local development and required for the isolated backend.

The offline integration demonstration needs no API key:

```sh
.venv/bin/python examples/reproduction/offline.py --out runs/offline-integration
```

It uses explicitly handwritten responses and deliberately generates a broken
adapter first. Fig executes the failed check, feeds the diagnostic back, applies
the next response's repair, executes the native probe, and builds/validates the
evaluator. This tests orchestration and repair, **not** autonomous model quality.

## Your research catalog

Distribute a source checkout with its licenses and an engine environment. Do not
include API keys, local environments or unrelated personal files. Create a lock
outside that catalog and reference both paths relative to the experiment manifest:

```sh
fig lock-catalog --games ./game-catalog --out ./catalog.lock.json
fig reproduce ./experiment.json --out ./runs/paper --image sha256:ENGINE_IMAGE_ID
```

The lock pins the catalog source tree. Added, removed and changed files invalidate
it (interpreter caches and local build environments are excluded). Catalog and
output trees must be separate. Exported native adapters must resolve dependencies
from the supplied game root; a source lock does not magically remove historical
absolute paths or install external engine dependencies. The older local catalog
still needs a distributable engine release before a collaborator can reproduce
all 184 entries. This command does not rewrite or repackage those originals.

The example manifest is the configuration schema in executable form:

- `version`: `fig-reproduction-1`.
- `games`, `catalog_lock`, `behavior_file`: relative to the configuration file.
- `models`: independent `design`, `mutation`, `evaluator` model IDs.
- `selection_policy`: `all_relevant` (default here) or `shortlist`.
- `decomposition`: `full` (historical default for version-1 manifests), `selection`
  (decompose for game selection, use the supplied definition for intervention design),
  or `none` (use the definition throughout, skipping the breakdown model call).
  New `fig build` and `build-suite` runs default to `selection`; changing a saved
  run's mode requires a new output directory.
- `intervention_batch_size`: default 8; all relevant games are processed in batches.
- `minimum_confidence`: design acceptance threshold, not measured efficacy.
- `budgets`: mutation tool steps, reported/estimated tokens, per-reply output tokens,
  elapsed seconds, and evaluator repair attempts (at most three). Individual checks
  also have a timeout. Token budgets count input and output across every step, and
  the agent resends its request each step, so raising `mutation_tokens` alone buys
  fewer additional steps than it appears to. `mutation_output_tokens` defaults to
  6,000 when omitted, matching the implementation suite's `--max-output-tokens`;
  it bounds worst-case step latency and still leaves ample room for a single write.

The `fig build`, `fig build-suite`, and reproduction CLI workflows default to all
relevant games. The Python `Fig.build` API retains its shortlist default for
compatibility. The reproduction workflow carries the classifier's
proposed changes into intervention generation, and records the policy explicitly.
This removes the implicit eight-game implementation ceiling. Acceptance remains
an explicit design decision; unsuccessful/unsupported pairings are retained.

## Mutation-agent contract

The shipped `MutationAgent` uses the existing structured JSON provider interface.
Each response requests a read, directory listing, file write, argv execution, or
finish operation. The bounded loop receives tool results, including failed checks.
All requests, responses, tool results and provider usage metadata are saved under
`implementation/agent-transcripts/`; the existing generation mechanism archives
input/output snapshots, runtime versions and source fingerprints.

An implemented entry exports:

- a callable factory (`module:callable`);
- an explicit list of generated source files, hashed by Fig;
- a validation argv and a native-probe argv;
- full final rules, focal role, real trace schema, observable/hidden fields, and
  pinned evaluator source files returned by the probe;
- at least one actual native transition trace conforming to that schema.

`{python}`, `{games}`, `{workspace}` placeholders resolve in the selected backend.
The probe prints a single JSON object with `input` (EvaluatorInput) and `traces`.
Fig executes both final commands, checks exit status and source integrity, validates
native trace structure and the manifest, then passes the contract to EvaluatorBuilder.
The model cannot establish execution simply by writing `passed: true`.
A generated test can still be inadequate: structural validation is not independent
scientific validation of the mechanism. Release benchmark-specific held-out
engineering checks and human-labeled evaluator cases as part of paper validation.

## Resume, failures and old artifacts

Repeat the same command/output path to resume. Completed prompted stages use their
fingerprinted responses. A completed implementation is accepted only with a
successful archived generation receipt and intact hashes. Failed implementations
restart the bounded coding loop against the same frozen request and saved workspace;
they are not silently labeled completed. Evaluator stages have their own saved
attempts and cache. Changed configuration, source or runtime requires a new output.
An interrupted loop restarts its per-attempt budget; do not treat retries as free
when reporting total construction cost. Receipts preserve every attempt.

`reproduction.json` reports success, incomplete/blocked/unsupported outcomes, or
failure. Only a fully successful run exits zero. No model-player evaluations or
behavior estimates are produced by this command.

Old games remain useful as regression fixtures and evaluation targets after
checking their sources, engineering tests and evaluator bindings. Do not rename
those outputs as fresh autonomous generations. For the paper, run the frozen
release afresh, report human interventions and all failures, and preserve the
original development outputs separately.

Artifact replay and stochastic regeneration are different claims. Publish the
source archive/wheel, exact dependency lock, engine image digest, catalog lock,
experiment manifest and full run artifacts. Model regeneration need not yield
identical source. Pin a model snapshot when available and report backend-returned
identity/settings rather than inventing unavailable seeds or guarantees.

To execute the new generation's engineering checks again without model calls:

```sh
fig check-implementation runs/paper/build/implementation --execution local
```

Use `--image sha256:...` for isolated replay. This executes both recorded commands,
checks the native contract and revalidates source hashes. It does not modify the
original generation receipt. `validate-implementation` retains its historical,
read-only hash-validation behavior; it does not execute tests. Legacy entries
without an argv/probe contract require their documented engineering commands.

For a collaborator who unpacks the run and catalog in different locations:

```sh
fig replay ./downloaded-run --games ./downloaded-catalog --execution local
```

`replay` verifies the catalog lock and successful generation archive, executes
engineering checks, and replays evaluator tests against the relocated variant.
It substitutes locations only; frozen requests, content hashes and generation
history are not rewritten. Install the release's recorded dependency versions.
The generated adapter must use the supplied game root rather than hard-coded paths.
