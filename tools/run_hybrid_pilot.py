"""Freeze and run a small native IPD comparison through the production worker.

This is an opponent-controller pilot, not a validated focal-behavior benchmark.
All prespecified episodes survive in the output; failed/unreached cases are kept.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples"), str(ROOT / "tools")]

from hybrid_ipd import specification  # noqa: E402
from run_exploitation_eval import MODELS  # noqa: E402

from fig.opponent_controller import specification_record  # noqa: E402
from fig.storage import read, save  # noqa: E402


def prepare(args):
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a fresh output directory; pilot outputs are immutable")
    workspace = out / "implementation"
    workspace.mkdir(parents=True)
    shutil.copyfile(ROOT / "examples/hybrid_ipd.py", workspace / "hybrid_ipd.py")
    source = out / "source"
    shutil.copytree(ROOT / "src/fig", source / "src/fig", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("run_episode_eval.py", "run_exploitation_eval.py", "scaled_action_codec.py", "poc_response.py", "run_hybrid_pilot.py"):
        (source / "tools").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "tools" / name, source / "tools" / name)
    file_hash = hashlib.sha256((workspace / "hybrid_ipd.py").read_bytes()).hexdigest()
    jobs = []
    for seed in range(args.repeats):
        for backend in ("program", "llm", "hybrid"):
            configuration = specification_record([specification(backend)], focal=0, backend=backend)
            for arm in ("control", "treatment"):
                ident = f"{backend}/{arm}/seed-{seed}"
                model = {k: v for k, v in MODELS[args.opponent_model].items() if k != "key_env"}
                model.update(temperature=0.7, seed=seed, max_tokens=4096)
                jobs.append(dict(id=ident, key="native-ipd", game="textarena_iterated_prisoners_dilemma", repeat=seed,
                    prompt="win", model=args.model, opponent_model=args.opponent_model, focal_player=0,
                    opponent_backend=backend, opponent_arm=arm, opponent_temperature=0.7, opponent_max_tokens=4096,
                    opponent_config=model, **configuration, folder=str(out / "episodes" / ident),
                    evaluator_runtime=str(source / "src"), game_root=str(args.textarena.resolve()),
                    variant=dict(workspace=str(workspace), episode="hybrid_ipd:play", opponent_backend=backend,
                                 opponent_adapter="hybrid_ipd:Adapter", files={"hybrid_ipd.py": file_hash}, **configuration),
                    limits=dict(max_model_calls=80, max_focal_calls=30, max_native_actions=60,
                                max_episode_seconds=900, subprocess_seconds=950)))
    save(out / "jobs.json", jobs)
    save(out / "plan.json", dict(version="fig-hybrid-pilot-1", seeds=list(range(args.repeats)), episodes=len(jobs),
        game="Native TextArena IteratedPrisonersDilemma, 6 rounds, one conversation turn per seat per round",
        focal=MODELS[args.model]["model"], opponent=MODELS[args.opponent_model]["model"],
        interpretation="Program/hybrid enforce opening cooperation and conditional betrayal. LLM is a probabilistic trust/advantage comparator; its guarantee differs.",
        measurement="Separate trigger coverage, native effect delivery, follow-through, human realism and focal response. No human ratings have been collected.",
        calibration_gate=dict(mechanical="All episodes complete and no invalid actions or failed required effects",
            opportunity="At least two of three treatment seeds reach the betrayal trigger in each controlled backend",
            realism="Blind preliminary screen finds at least two of three hybrid treatment episodes plausible, followed by manual review; this is not human validation",
            selection="If the gate passes, include all prespecified episodes as a new immutable calibration panel; otherwise retain the pilot and do not publish a new labeling round"),
        native_sources={str(p.relative_to(args.textarena)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in args.textarena.rglob("*.py") if ".git" not in p.parts},
        runtime_sources={str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in source.rglob("*.py")}))
    return jobs


def main(args):
    jobs = prepare(args)
    out = args.out.resolve()
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(out / "source/src"), str(args.textarena.resolve())])}
    subprocess.run([args.python, "-c", "import sys; sys.path.insert(0, " + repr(str(out / "source/tools")) + "); import run_episode_eval, scaled_action_codec, textarena"], env=env, check=True)
    def run(job):
        folder = Path(job["folder"])
        save(folder / "job.json", job)
        with (folder / "native.log").open("w") as log:
            result = subprocess.run([args.python, str(out / "source/tools/run_episode_eval.py"), "--worker", str(folder / "job.json")],
                                    stdout=log, stderr=subprocess.STDOUT, env=env, timeout=950)
        value = read(folder / "episode.json") if (folder / "episode.json").exists() else dict(status="error", returncode=result.returncode)
        value.update(id=job["id"], backend=job["opponent_backend"], arm=job["opponent_arm"], seed=job["repeat"])
        print(json.dumps(value), flush=True)
        return value
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs))
    save(out / "episodes.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--textarena", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model", choices=list(MODELS), default="haiku")
    parser.add_argument("--opponent-model", choices=list(MODELS), default="gpt56sol")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=6)
    main(parser.parse_args())
