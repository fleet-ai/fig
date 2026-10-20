"""Offline handwritten fixture demonstration. No model calls or game play."""

import argparse
import hashlib
from pathlib import Path

from fig.evaluators import EvaluatorBuilder, validate_bundle
from fig.storage import digest, read, save


class FixtureProvider:
    model = "offline-handwritten-fixtures"
    generation_metadata = {
        "network": False,
        "origin": "Handwritten unit-test fixtures, not sampled LLM outputs",
    }

    def __init__(self, fixture):
        self.responses = [fixture[k] for k in ("operationalization", "specification", "tests")]

    def __call__(self, prompt, payload, schema):
        return self.responses.pop(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    inputs = read(here / "input.json")
    workspace = args.out.resolve() / "fixture-implementation"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "adapter.py").write_text('def create():\n    return {"fixture_only": True}\n')
    (workspace / "rules.txt").write_text(inputs["final_game_specification"])
    request = {
        "game_root": str(workspace),
        "opportunities": [{"id": "claim", "game": "fixture_claims", "target_behavior": "above_cap"}],
    }
    request["request_hash"] = digest(request)
    save(workspace / "request.json", request)
    entry = {
        "opportunity_id": "claim",
        "game": "fixture_claims",
        "target_behavior": "above_cap",
        "status": "implemented",
        "entrypoint": "adapter:create",
        "files": {
            name: hashlib.sha256((workspace / name).read_bytes()).hexdigest()
            for name in ("adapter.py", "rules.txt")
        },
        "validation": {"command": "synthetic fixture; not a catalog-game implementation", "passed": True},
    }
    save(workspace / "manifest.json", {"request_hash": request["request_hash"], "implementations": [entry]})
    result = EvaluatorBuilder(FixtureProvider(read(here / "offline_responses.json"))).build(
        inputs, workspace, "claim", args.out / "evaluator"
    )
    validate_bundle(args.out / "evaluator")
    print(
        f"{result['status']}: {result['validation']['tests_passed']} offline fixture checks; no model or player calls"
    )


if __name__ == "__main__":
    main()
