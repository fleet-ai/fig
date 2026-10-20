"""Build each behavior independently, retaining successes if another fails."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .behaviors import load_behaviors
from .pipeline import Fig
from .players import player_setup
from .storage import read, save


def build_suite(
    behaviors_file,
    game_root,
    run_dir,
    provider_factory,
    *,
    agent_factory=None,
    prompt_dir=None,
    workers=1,
    minimum_confidence=0.8,
    stop_after="implementation",
    selection_policy="all_relevant",
    intervention_batch_size=8,
    catalog_file=None,
    prior_index=None,
    decomposition="selection",
    generic_shadow=None,
    opponent_backend="auto",
    construction="catalog",
    generation_count=10,
):
    if workers < 1:
        raise ValueError("workers must be positive")
    rows = load_behaviors(behaviors_file)
    run_dir = Path(run_dir)
    setup_path = run_dir / "player_setup.json"
    if setup_path.exists() and read(setup_path) != player_setup():
        raise ValueError("Player prompt changed; choose a new suite directory")
    save(setup_path, player_setup())
    if (run_dir / "prompts.json").exists() and read(run_dir / "prompts.json") != rows:
        raise ValueError("Active behavior prompts changed; choose a new suite directory")
    save(run_dir / "prompts.json", rows)

    def build(row):
        try:
            result = Fig(provider_factory(), game_root, prompt_dir, catalog_file=catalog_file).build(
                row["behavior"],
                run_dir / row["id"],
                agent=agent_factory() if agent_factory else None,
                minimum_confidence=minimum_confidence,
                stop_after=stop_after,
                selection_policy=selection_policy,
                intervention_batch_size=intervention_batch_size,
                prior_index=prior_index,
                decomposition=decomposition,
                generic_shadow=generic_shadow,
                opponent_backend=opponent_backend,
                construction=construction,
                generation_count=generation_count,
            )
            return {"id": row["id"], "name": row["name"], **result}
        except Exception as error:
            result = {
                "id": row["id"],
                "name": row["name"],
                "status": "failed",
                "error": str(error),
                "evaluations_run": False,
            }
            save(run_dir / row["id"] / "failure.json", result)
            return result

    by_id = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(build, row): row["id"] for row in rows}
        for future in as_completed(pending):
            result = future.result()
            by_id[result["id"]] = result
            save(
                run_dir / "suite.json",
                {
                    "behaviors": [by_id[r["id"]] for r in rows if r["id"] in by_id],
                    "complete": len(by_id) == len(rows),
                    "evaluations_run": False,
                },
            )
    return {"behaviors": [by_id[r["id"]] for r in rows], "complete": True, "evaluations_run": False}
