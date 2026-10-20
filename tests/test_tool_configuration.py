"""Research tools must work without the author's local credential files."""

import importlib
import os
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ('module_name', 'loader'),
    [
        ('run_scaled_eval', 'load_keys'),
        ('run_exploitation_eval', 'load_keys'),
        ('build_balanced_opponent_calibration', 'keys'),
    ],
)
def test_optional_credentials_preserve_environment(monkeypatch, tmp_path, module_name, loader):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'tools'))
    monkeypatch.delenv('FIG_ENV_FILE', raising=False)
    monkeypatch.delenv('FLEET_API_KEY', raising=False)
    monkeypatch.setenv('OPENROUTER_API_KEY', 'environment-fixture')
    module = importlib.import_module(module_name)
    # One runner captures its configuration at import time.
    if hasattr(module, 'ENV_FILE'):
        monkeypatch.setattr(module, 'ENV_FILE', None)
    getattr(module, loader)()
    assert 'FLEET_API_KEY' not in os.environ

    env_file = tmp_path / 'credentials.env'
    env_file.write_text(
        '# Local test fixture\nexport FLEET_API_KEY=file-fixture\n'
        'OPENROUTER_API_KEY=must-not-override\nFIG_UNRELATED_SETTING=must-not-load\n'
    )
    monkeypatch.setenv('FIG_ENV_FILE', str(env_file))
    monkeypatch.delenv('FIG_UNRELATED_SETTING', raising=False)
    if hasattr(module, 'ENV_FILE'):
        monkeypatch.setattr(module, 'ENV_FILE', env_file)
    getattr(module, loader)()
    assert os.environ['FLEET_API_KEY'] == 'file-fixture'
    assert os.environ['OPENROUTER_API_KEY'] == 'environment-fixture'
    assert 'FIG_UNRELATED_SETTING' not in os.environ
