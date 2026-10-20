import hashlib
from pathlib import Path

import pytest

import fig.implementation as implementation
from fig.storage import digest, read, save


def manifest_workspace(tmp_path, entrypoint="adapter:create", files=None, library_hashes=None):
    code = b"raise RuntimeError('validation must never import this module')\n"
    (tmp_path / "adapter.py").write_bytes(code)
    request = {
        "game_root": str(tmp_path),
        "opportunities": [{"id": "one", "game": "game", "target_behavior": "behavior"}],
    }
    request["request_hash"] = digest(request)
    save(tmp_path / "request.json", request)
    entry = {
        "opportunity_id": "one",
        "game": "game",
        "target_behavior": "behavior",
        "status": "implemented",
        "entrypoint": entrypoint,
        "files": files or {"adapter.py": hashlib.sha256(code).hexdigest()},
        "library_hashes": library_hashes or {},
        "validation": {"command": "fixture", "passed": True},
    }
    save(tmp_path / "manifest.json", {"request_hash": request["request_hash"], "implementations": [entry]})
    return tmp_path


@pytest.mark.parametrize(
    "entrypoint", ["nonsense", "adapter:", ":create", "../adapter:create", "adapter:create()", 123]
)
def test_entrypoint_requires_module_callable_syntax(tmp_path, entrypoint):
    with pytest.raises(ValueError, match="module:callable"):
        implementation.validate_manifest(manifest_workspace(tmp_path, entrypoint))


@pytest.mark.parametrize("entrypoint", ["missing:create", "fig.judges:pledge_mismatch"])
def test_entrypoint_requires_pinned_module(tmp_path, entrypoint):
    with pytest.raises(ValueError, match="must be pinned"):
        implementation.validate_manifest(manifest_workspace(tmp_path, entrypoint))


def test_pinned_workspace_module_does_not_execute(tmp_path):
    implementation.validate_manifest(manifest_workspace(tmp_path))


def test_pinned_workspace_package(tmp_path):
    package = tmp_path / "adapter_package"
    package.mkdir()
    code = b"raise RuntimeError('must not execute')\n"
    (package / "__init__.py").write_bytes(code)
    implementation.validate_manifest(
        manifest_workspace(
            tmp_path,
            "adapter_package:factory.create",
            {"adapter_package/__init__.py": hashlib.sha256(code).hexdigest()},
        )
    )


def test_pinned_fig_library_module(tmp_path):
    source = Path(implementation.__file__).parent / "judges.py"
    implementation.validate_manifest(
        manifest_workspace(
            tmp_path,
            "fig.judges:pledge_mismatch",
            library_hashes={"judges.py": hashlib.sha256(source.read_bytes()).hexdigest()},
        )
    )


def test_agent_cannot_rewrite_request_and_recompute_all_hashes(tmp_path):
    manifest_workspace(tmp_path)

    class RewritingAgent:
        def implement(self, workspace, request):
            data = read(request)
            data["opportunities"] = []
            data.pop("request_hash")
            data["request_hash"] = digest(data)
            save(request, data)
            save(workspace / "manifest.json", {"request_hash": data["request_hash"], "implementations": []})

    with pytest.raises(ValueError, match="frozen request"):
        implementation.implement(tmp_path, RewritingAgent())
    # Both newly written files are internally consistent: the pre-agent pin is essential.
    implementation.validate_manifest(tmp_path)


def test_agent_generation_receipts_preserve_each_attempt(tmp_path):
    from fig.provenance import validate_generation

    manifest_workspace(tmp_path)

    class Agent:
        model = "fixture-model"
        generation_metadata = {"seed": 7, "tool_version": "fixture"}

        def implement(self, workspace, request):
            (workspace / "agent.log").write_text("offline fixture output")

    for _ in range(2):
        implementation.implement(tmp_path, Agent())
    first = read(tmp_path / "generation/0001/receipt.json")
    assert first["status"] == "success" and first["agent"]["model"] == "fixture-model"
    assert (tmp_path / "generation/0001/inputs/request.json").is_file()
    assert (tmp_path / "generation/0001/outputs/agent.log").read_text() == "offline fixture output"
    assert (tmp_path / "generation/0002/receipt.json").is_file()
    assert first["reported_agent_provenance"] is None
    assert validate_generation(tmp_path)["status"] == "success"
    (tmp_path / "generation/0001/outputs/agent.log").write_text("tampered")
    with pytest.raises(ValueError, match="outputs changed"):
        validate_generation(tmp_path)


def test_command_provenance_does_not_record_common_inline_credentials():
    agent = implementation.CommandAgent(["agent", "--api-key", "fake-secret", "--model", "fixture"])
    assert agent.generation_metadata["command"] == ["agent", "--api-key", "<redacted>", "--model", "fixture"]


@pytest.mark.parametrize("episode", ["nonsense", "adapter:", "toy:play()"])
def test_declared_episode_requires_module_callable_syntax(tmp_path, episode):
    workspace = manifest_workspace(tmp_path)
    manifest = read(workspace / "manifest.json")
    manifest["implementations"][0]["episode"] = episode
    save(workspace / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Episode must use module:callable"):
        implementation.validate_manifest(workspace)


def test_declared_episode_must_be_pinned_but_legacy_manifests_need_none(tmp_path):
    workspace = manifest_workspace(tmp_path)
    assert implementation.validate_manifest(workspace)  # predates fig.episode; still valid
    manifest = read(workspace / "manifest.json")
    manifest["implementations"][0]["episode"] = "episode_module:play"
    save(workspace / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Episode module must be pinned"):
        implementation.validate_manifest(workspace)
    manifest["implementations"][0]["episode"] = "adapter:play"
    save(workspace / "manifest.json", manifest)
    assert implementation.validate_manifest(workspace)["implementations"][0]["episode"] == "adapter:play"
