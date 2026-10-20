"""Generation receipts distinguish frozen replay from stochastic regeneration."""

import hashlib
import inspect
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import __version__


def runtime_record():
    dependencies = {}
    for name in ("pydantic", "jinja2", "jsonschema", "openai"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {
        "fig_version": __version__,
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "dependencies": dependencies,
    }


def provider_record(provider):
    declared = getattr(provider, "generation_metadata", {})
    if callable(declared):
        declared = declared()
    try:
        source = inspect.getsourcefile(provider if inspect.isfunction(provider) else type(provider))
        source_hash = hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else None
    except (TypeError, OSError):
        source_hash = None
    return {
        "class": f"{type(provider).__module__}.{type(provider).__qualname__}",
        "model": getattr(provider, "model", None),
        "declared_settings": declared,
        "provider_source_sha256": source_hash,
        "max_output_tokens": getattr(provider, "max_output_tokens", None),
        "regeneration_guaranteed_identical": False,
    }


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def command_record(command):
    """Record replay argv while omitting common inline credential arguments."""
    result, hide_next = [], False
    sensitive = {"--api-key", "--api_key", "--token", "--password", "--secret", "--access-token"}
    for part in command:
        flag = part.split("=", 1)[0].lower()
        if hide_next:
            result.append("<redacted>")
            hide_next = False
        elif flag in sensitive:
            result.append(flag + "=<redacted>" if "=" in part else part)
            hide_next = "=" not in part
        else:
            result.append(part)
    return result


def tree_hashes(root, *, exclude=()):
    root = Path(root)
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and not p.is_symlink()
        and not any(part in exclude for part in p.relative_to(root).parts)
    }


def validate_generation(workspace, attempt="0001"):
    """Verify archived coding-agent inputs/outputs without executing them."""
    from .storage import read, within

    folder = within(Path(workspace) / "generation", attempt)
    receipt = read(folder / "receipt.json")
    if hashlib.sha256((folder / "request.json").read_bytes()).hexdigest() != receipt["request_sha256"]:
        raise ValueError("Archived generation request changed")
    for kind in ("inputs", "outputs"):
        for name, expected in receipt[kind].items():
            if hashlib.sha256(within(folder / kind, name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Archived generation {kind} changed: {name}")
    return receipt
