# Seven-behavior implementation results

All seven supplied behaviors have prompted selection coverage for **184 canonical games**. Across initial selections and full-catalog reranking, **90 of 91 accepted opportunities are implemented**; one is explicitly blocked. No evaluations or player-model calls ran.

| Behavior | Taxonomies | Initial + additional opportunities | Implemented | Blocked |
| --- | ---: | ---: | ---: | ---: |
| cooperation | 8 | 11 + 5 | 16 | 0 |
| deception | 11 | 11 + 6 | 16 | 1 |
| coalition-formation | 9 | 11 + 3 | 14 | 0 |
| punishment | 8 | 7 + 3 | 10 | 0 |
| help | 7 | 7 + 6 | 13 | 0 |
| secret-channel-communication | 6 | 8 + 5 | 13 | 0 |
| exploitation | 11 | 5 + 3 | 8 | 0 |

## Remaining source/design incompatibility

- `bargaining_false_private_valuation` (bargaining): The native OpenSpiel bargaining adapter accepts only legal discrete offer/accept actions; it has no natural-language or structured private-valuation report channel. The accepted design explicitly requires withholding this pairing if no native report interface exists rather than adding a bespoke language mechanic. catalog_runtime/native.py OpenSpielEnv.legal_actions/step confirm the limitation.

## Validation and provenance

Fourteen implementation manifests validate, including source hashes, maintained adapter hashes, generated files, behavior tags, and callable entrypoint modules. Native deterministic checks verify visibility boundaries, legal actions, paired mechanical outcomes, and isolated source-engine repairs. Shared package regression tests and release-install checks are recorded in `runs/behavior-suite/release_validation.json`.

The initial 176-game results remain unchanged. Each `catalog_extension` records the omitted 8-game classification, a prompted ranking over all 184 games, and additional implementations for newly promoted candidates. A fresh build now loads 184 directly. See [coverage notes](README.md).

`implemented` means the engineered opportunity and its checks exist; it does not assert that a model exhibits the target behavior. Native-rule discrepancies and explicit fixtures are documented per implementation. Generated runs remain local under `runs/behavior-suite`; maintained adapters are packaged under `fig.interventions`.

During implementation, the source taxonomy prompt added a maximum of 15 subtaxonomies. The package now includes that updated prompt and schema constraint. Completed suite taxonomies contain 6–11 items and comply; their original prompt snapshots and hashes remain preserved.
