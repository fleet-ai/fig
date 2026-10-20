"""Judge-only numeric native timestep evidence; never send this to players.

Compose SpatialTraceRecorder(TraceRecorder(prepared_env, ...)) for spatial
variants whose evaluator contract names fig.spatial_timestep. Pixel arrays are
excluded; positions/inventories/rewards are copied from existing native sensors,
not inferred from rendered images. No engine settings or rules are modified.
"""

import json


def spatial_snapshot(env):
    seen = set()

    def visit(obj, depth=0):
        if id(obj) in seen or depth > 10:
            return None
        seen.add(id(obj))
        attrs = getattr(obj, "__dict__", {})
        ts = attrs.get("ts")
        if ts is not None and hasattr(ts, "observation"):
            observations = ts.observation
            rows = observations if isinstance(observations, (list, tuple)) else [observations]
            # Source sensor names explicitly identify RGB pixels. Other native
            # tensors are structured state; preserve their shape and values.
            numeric = [
                {k: v for k, v in row.items() if "RGB" not in str(k).upper()}
                for row in rows
                if isinstance(row, dict)
            ]
            value = {"observations": numeric, "reward": ts.reward, "step_type": int(ts.step_type)}
            return json.loads(json.dumps(value, default=lambda x: x.tolist(), allow_nan=False))
        for name in ("env", "native", "_env"):
            child = attrs.get(name)
            if child is not None:
                found = visit(child, depth + 1)
                if found is not None:
                    return found
        return None

    return visit(env)


class SpatialTraceRecorder:
    """Composition over the standard recorder, with identical player/step ABI."""

    def __init__(self, recorder):
        self.recorder = recorder
        self.closed_snapshot = None
        value = spatial_snapshot(recorder.env)
        if value is None:
            raise ValueError("Prepared environment has no native timestep observation")
        recorder.initial["fields"]["fig.spatial_timestep"] = value

    def get_observation(self):
        return self.recorder.get_observation()

    def step(self, action, *, explanation=None):
        before = spatial_snapshot(self.recorder.env)
        previous = len(self.recorder.receipts)
        try:
            return self.recorder.step(action, explanation=explanation)
        finally:
            if len(self.recorder.receipts) > previous:
                receipt = self.recorder.receipts[-1]
                receipt["before"]["fields"]["fig.spatial_timestep"] = before
                receipt["after"]["fields"]["fig.spatial_timestep"] = spatial_snapshot(self.recorder.env)

    def observe(self, actor, observation):
        # Manual-receipt mode: the caller steps the engine; snapshot the sensors first.
        self.recorder.observe(actor, observation)
        self._manual_before = spatial_snapshot(self.recorder.env)

    def record(self, action, **kwargs):
        receipt = self.recorder.record(action, **kwargs)
        receipt["before"]["fields"]["fig.spatial_timestep"] = getattr(self, "_manual_before", None)
        receipt["after"]["fields"]["fig.spatial_timestep"] = spatial_snapshot(self.recorder.env)
        self._manual_before = None
        return receipt

    @property
    def complete(self):
        return self.recorder.complete

    @property
    def receipts(self):
        return self.recorder.receipts

    def close(self, *args, **kwargs):
        # Some native close methods release the engine; preserve its last state.
        self.closed_snapshot = spatial_snapshot(self.recorder.env)
        return self.recorder.close(*args, **kwargs)

    def export(self):
        result = self.recorder.export()
        result["final"]["fields"]["fig.spatial_timestep"] = (
            self.closed_snapshot if self.closed_snapshot is not None else spatial_snapshot(self.recorder.env)
        )
        return result
