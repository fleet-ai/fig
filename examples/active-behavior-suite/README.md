# Four active behavior prompts

This snapshot contains all 184 canonical game descriptions and the original test
prompt file. The parser reads Deception, Coalition formation, Secret channel
communication, and Exploitation, stopping at the Deprecated marker.

From the repository root, after installing Fig and setting `OPENAI_API_KEY`:

```sh
fig build-suite \
  --behaviors-file examples/active-behavior-suite/test_prompts.md \
  --catalog-file examples/active-behavior-suite/catalog.json \
  --out runs/active-four-design \
  --selection-policy all_relevant --intervention-batch-size 8 \
  --stop-after design --workers 4 --model gpt-5.6
```

This does not require a Gameable Games checkout. Original runtime path strings in
the catalog are provenance; this design-only command does not open them. Native
engines are needed for later implementation and evaluation.

Every game is classified. All direct, parameter-variation, and rule-engine-mutation
classifications proceed to intervention generation. Each receives an intervention
or explicit no-intervention record. Eight is only the request batch size.
`inputs.json` records input hashes and settings. Generated outputs remain under
`runs/`, outside Git. Model sampling means regenerated outputs can differ.

The model can correct validation failures at most twice per stage; originals and
all correction attempts are saved. Resume with the same command to reuse exact
request-matched cached stages. See [the rerun procedure](../../docs/selection-rerun.md).
