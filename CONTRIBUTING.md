# Contributing to Fig

Install from a checkout with Python 3.11 or later:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
ruff check src tests
python -m build
```

The default tests use local fixtures and fake providers; no API key is needed.
Native catalog integration tests require a compatible engine checkout and its
optional dependencies. Set `FIG_GAME_ROOT=/path/to/gameable_games` to opt into
those tests. Missing native engines do not prevent running the core suite.

Before changing construction or evaluation behavior, preserve the distinction
between handwritten fixtures, model-generated artifacts, and measured outcomes.
Add regression coverage for behavior changes. Keep prompts and frozen provenance
inputs intact unless the change explicitly requires a new experiment configuration.

Use a fresh output directory when inputs or source fingerprints change. Generated
runs, environments, and credentials are ignored by Git. Do not commit them.

Research scripts under `tools/` are source-checkout utilities. Some require archived
campaign manifests or native engines that are not shipped. See the
[tool guide](docs/tools.md) before running them. Prefer `fig --help` and the
portable examples for first use.

Please open an issue with the command, Python version, relevant package versions,
and a small reproducer. Remove credentials and private run content from reports.
For pull requests, describe the behavior change and the checks you ran.
