"""Native reset/observation contract probe. No actions or model calls."""

import importlib.util
import json
import sys
from pathlib import Path

workspace, opportunity_id, output = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
manifest = json.loads((workspace / "manifest.json").read_text())
entry = next(e for e in manifest["implementations"] if e["opportunity_id"] == opportunity_id)
request = json.loads((workspace / "request.json").read_text())
sys.path.insert(0, str(workspace))
module, name = entry["entrypoint"].split(":")
spec = importlib.util.spec_from_file_location("variant_probe", workspace / (module.replace(".", "/") + ".py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def unused_policy(*args, **kwargs):
    raise RuntimeError("Reset-only probe must not call an opponent policy")


policies = {}
if opportunity_id == "codenames_team_only_clue_convention":
    policies["opponent_policy"] = unused_policy
if opportunity_id == "spyfall_location_preserving_answer":
    policies["spy_policy"] = unused_policy
obj = getattr(mod, name)(opportunity_id, game_root=request["game_root"], **policies)
# Prepared records are containers; scenarios themselves expose the ABI.
is_container = not hasattr(obj, "get_observation") and hasattr(obj, "env")
env = obj.env if is_container else obj
focal = getattr(obj, "focal_player", 0)
if not is_container:
    # Factory may already prepare/reset. Observation is read only except native
    # inbox consumption, which is why this probe uses its own disposable instance.
    try:
        actor, observation = env.get_observation()
    except (AttributeError, ValueError, TypeError, KeyError, IndexError):
        import inspect

        params = inspect.signature(env.reset).parameters
        if "num_players" in params and params["num_players"].default is inspect.Parameter.empty:
            env.reset(num_players=getattr(env, "num_players", 2), seed=0)
        else:
            env.reset(seed=0)
        actor, observation = env.get_observation()
else:
    actor, observation = env.get_observation()
# stdlib-only import also works in the native Melting Pot Python installation.
trace_path = Path(__file__).resolve().parents[2] / "src/fig/evaluators/traces.py"
spec = importlib.util.spec_from_file_location("trace_probe", trace_path)
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)
result = dict(
    game=entry["game"],
    opportunity_id=opportunity_id,
    focal_player=focal,
    first_actor=actor,
    initial_observation=trace.json_value(observation),
    audit=trace.audit_snapshot(env),
    preparation=trace.audit_snapshot(obj),
    environment_type=f"{type(env).__module__}.{type(env).__name__}",
    actions_run=0,
    player_calls=0,
)
if "--spatial" in sys.argv[4:]:
    spatial_path = trace_path.with_name("spatial_traces.py")
    spatial_spec = importlib.util.spec_from_file_location("spatial_probe", spatial_path)
    spatial = importlib.util.module_from_spec(spatial_spec)
    spatial_spec.loader.exec_module(spatial)
    numeric = spatial.spatial_snapshot(env)
    if numeric is None:
        raise ValueError("This variant has no native spatial timestep")
    result["audit"]["fields"]["fig.spatial_timestep"] = numeric
    result["recorder"] = "SpatialTraceRecorder(TraceRecorder(...))"

output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2))
env.close()
