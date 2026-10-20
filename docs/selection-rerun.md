# Frozen selection and intervention-design reruns

Run the four active prompts without manually choosing games or editing outputs:

```sh
fig build-suite \
  --behaviors-file examples/active-behavior-suite/test_prompts.md \
  --games /path/to/gameable_games \
  --out runs/active-design \
  --selection-policy all_relevant \
  --intervention-batch-size 8 \
  --stop-after design --workers 4 --model gpt-5.6
```

The parser stops at the trailing Deprecated heading. The prompt text above it is
preserved. Every canonical game is classified. Every relevant game is sent to
intervention generation, in batches for request size only; eight is not a total
selection cap. Each selected game must receive an intervention or an explicit
no_intervention record. Confidence filtering is recorded separately, and all
proposals remain available. Failures are recorded rather than manually patched.
Each prompted stage can ask the model to correct schema or semantic validation
errors at most twice. Original responses remain intact; correction requests,
responses, errors, and usage are retained under `validation_repairs/`. Exhausting
the budget records a failure. Resuming reuses those attempts and does not grant
another repair budget or reroll valid responses.

For reproducing design without installing native game engines, replace `--games`
with `--catalog-file /path/to/frozen-catalog.json`. This takes the exact catalog
list saved by a prior run. It is supported only with `--stop-after design`.
The run needs a model-provider credential in the environment; credentials are
never included in the reproduction files. Reuse the identical output directory
to resume fingerprint-matched stages; changed inputs need a new directory.

A self-contained research run should retain the source snapshot, dependency lock,
raw behavior prompts, full catalog snapshot, model/settings, launcher, and all
stage requests/responses/usage. Generated choices must remain unedited. This
command generates designs; it does not implement game mutations, build evaluators,
or run model players.
