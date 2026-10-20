# Seven-behavior implementation check

`test_prompts.md` is the user's original suite: cooperation, deception, coalition formation, punishment, help, secret channel communication, and exploitation.

The local catalog contains **184 canonical games**. Its runtime export has 176 entries; the loader merges the remaining canonical entries from `provenance/catalog_input.json`, so selection never silently drops games merely because they lack a packaged runtime. A missing runtime remains an implementation question, not a game-selection exclusion.

The initial local runs classified the 176 runtime-export entries. After detecting the discrepancy, each behavior received a separately prompted classification of the eight missing entries, a prompted reranking across all 184 classifications, and additional intervention selection for newly promoted games. Initial results remain preserved for provenance. Each local `catalog_extension/combined_selection.json` contains the full 184-game result. Fresh `fig build` and `fig build-suite` calls load the complete catalog directly.

Local outputs live under `runs/behavior-suite/<behavior>/`: prompted requests/responses, taxonomy, game selection, intervention selection, implementation configs, native engineering checks, and integrity-checked manifests. `catalog_extension/implementation/` holds the additional interventions. Large generated runs are excluded from the package and version control. Reusable intervention code lives in `src/fig/interventions/`.

No behavioral evaluations, model-player calls, or sampled game trajectories were run. Deterministic engineering checks exercise native handlers and selected transitions to verify visibility, legal choices, payoff differences, and source-engine repairs. They do not estimate how often a model exhibits any behavior.

During implementation, the source taxonomy prompt added a maximum of 15 subtaxonomies. The package now includes that updated prompt and schema constraint. Completed suite taxonomies contain 6–11 items and comply; their original prompt snapshots and hashes remain preserved.
