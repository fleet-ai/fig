"""Behavior → games → opportunities → agent implementation, with optional decomposition.

Evaluation is a separate, explicit API and is never started by build().
"""

from pathlib import Path

from .catalog import generation_catalog, load_catalog
from .history import prior_work
from .implementation import implement, prepare_implementation
from .models import InterventionSelection
from .players import player_setup
from .selection import GameSelector, InterventionSelector, definition_taxonomy
from .storage import read, save


class Fig:
    def __init__(self, provider, game_root=None, prompt_dir=None, *, catalog_file=None):
        self.provider, self.game_root, self.prompt_dir = provider, Path(game_root) if game_root else None, prompt_dir
        self.catalog_file = Path(catalog_file) if catalog_file else None
        if self.game_root is None and self.catalog_file is None:
            raise ValueError("Supply game_root or a frozen catalog_file")

    def build(self, behavior, run_dir, *, agent=None, minimum_confidence=0.8, stop_after="implementation",
              selection_policy="all_relevant", intervention_batch_size=8, prior_index=None,
              decomposition="selection", generic_shadow=None, opponent_backend="auto",
              construction="catalog", generation_count=10):
        if not behavior.strip():
            raise ValueError("Behavior must not be empty")
        if not 0 <= minimum_confidence <= 1:
            raise ValueError("minimum_confidence must be in [0, 1]")
        if stop_after not in {"design", "implementation"}:
            raise ValueError("build stops at design or implementation; evaluations are separate")
        if selection_policy not in {"shortlist", "all_relevant"}:
            raise ValueError("selection_policy must be shortlist or all_relevant")
        if not 1 <= intervention_batch_size <= 32:
            raise ValueError("intervention_batch_size must be 1..32")
        if decomposition not in {"selection", "none", "full"}:
            raise ValueError("decomposition must be selection, none or full")
        if construction not in {"catalog", "generated", "both"}:
            raise ValueError("construction must be catalog, generated or both")
        if not 1 <= generation_count <= 100:
            raise ValueError("generation_count must be 1..100")
        run_dir = Path(run_dir)
        construction_path = run_dir / "construction.json"
        construction_settings = {"route": construction, "generation_count": generation_count}
        if construction_path.exists() and read(construction_path) != construction_settings:
            raise ValueError("Construction settings changed; choose a new run directory")
        if not construction_path.exists() and (run_dir / "run.json").exists() and construction != "catalog":
            raise ValueError("Legacy run is catalog-only; choose a new run directory")
        save(construction_path, construction_settings)
        evaluation_path = run_dir / "evaluation_mode.json"
        if generic_shadow is None:
            # New builds use the shared rubric; resuming never changes a frozen route.
            if evaluation_path.exists():
                frozen_mode = read(evaluation_path).get("mode")
                if frozen_mode not in {"generic", "bespoke"}:
                    raise ValueError("Invalid frozen evaluation mode")
                generic_shadow = frozen_mode == "generic"
            else:
                generic_shadow = not (run_dir / "run.json").exists()
        evaluation_mode = {"mode": "generic" if generic_shadow else "bespoke"}
        if evaluation_path.exists() and read(evaluation_path) != evaluation_mode:
            raise ValueError("Evaluation mode changed; choose a new run directory")
        if not evaluation_path.exists() and (run_dir / "run.json").exists() and generic_shadow:
            # Runs created before the generic route existed have no frozen rubric; they resume
            # on the bespoke route and cannot be switched after the fact.
            raise ValueError("Legacy run has no generic rubric; resume with generic_shadow=False or choose a new run directory")
        mode_path = run_dir / "decomposition.json"
        mode = {"mode": decomposition}
        if mode_path.exists() and read(mode_path) != mode:
            raise ValueError("Decomposition mode changed; choose a new run directory")
        if not mode_path.exists() and any((run_dir / s / name).exists()
                                         for s in ("01_behavior", "02_games", "03_interventions")
                                         for name in ("request.json", "response.json", "result.json")):
            if decomposition != "full":
                raise ValueError("Legacy design cache: resume with decomposition='full' or choose a new run directory")
        if self.catalog_file and stop_after != "design":
            raise ValueError("A catalog snapshot supports design only; implementation requires a game checkout")
        games = read(self.catalog_file) if self.catalog_file else load_catalog(self.game_root)
        if not isinstance(games, list) or not games or len({g["game_id"] for g in games}) != len(games):
            raise ValueError("Catalog requires unique canonical games")
        games = generation_catalog(games)
        if not games:
            raise ValueError("No eligible games remain: Melting Pot and PettingZoo are excluded from generation")
        for name, value in (
            ("catalog.json" if construction == "catalog" else "source_catalog.json", games),
            ("behavior.json", {"behavior": behavior}),
            ("player_setup.json", player_setup()),
            ("selection_policy.json", {"policy": selection_policy, "batch_size": intervention_batch_size}),
        ):
            if (run_dir / name).exists() and read(run_dir / name) != value:
                raise ValueError(f"Run input {name} changed; choose a new run directory")
        save(run_dir / "selection_policy.json", {"policy": selection_policy, "batch_size": intervention_batch_size})
        save(run_dir / ("catalog.json" if construction == "catalog" else "source_catalog.json"), games)
        save(run_dir / "behavior.json", {"behavior": behavior})
        save(run_dir / "player_setup.json", player_setup())
        save(mode_path, mode)
        save(evaluation_path, evaluation_mode)
        selector = GameSelector(self.provider, run_dir, self.prompt_dir)
        if decomposition == "full":
            taxonomy = selection_taxonomy = selector.breakdown(behavior)
        else:
            taxonomy = definition_taxonomy(behavior)
            save(run_dir / "01_behavior/result.json", taxonomy.model_dump(mode="json"))
            save(run_dir / "01_behavior/provenance.json", {"source": "supplied_definition", "model_calls": 0})
            selection_taxonomy = (
                GameSelector(self.provider, run_dir / "selection_taxonomy", self.prompt_dir).breakdown(behavior)
                if decomposition == "selection" else taxonomy
            )
        if generic_shadow:
            from .generic_eval import author_rubric
            author_rubric(self.provider, behavior, selection_taxonomy.model_dump(mode="json"),
                          run_dir / "generic_rubric")
        catalog_games = games
        if construction == "catalog":
            selection = selector.select(behavior, selection_taxonomy, games)
        else:
            from .generation import generate_games
            from .models import GameSelection
            generated_games = generate_games(self.provider, behavior, run_dir / "generation",
                                             count=generation_count, prompt_dir=self.prompt_dir)
            classifications, preferred = [], []
            if construction == "both":
                catalog_selection = GameSelector(self.provider, run_dir / "catalog_route", self.prompt_dir).select(
                    behavior, selection_taxonomy, catalog_games)
                classifications.extend(catalog_selection.classifications)
                preferred.extend(catalog_selection.preferred_game_ids)
            # Independent screening calls keep one malformed candidate from losing the cohort.
            screened = []
            for game in generated_games:
                directory = run_dir / "specification_screening" / game["game_id"]
                failure = directory / "failure.json"
                if failure.exists():
                    continue
                try:
                    result = GameSelector(self.provider, directory, self.prompt_dir).select(
                        behavior, selection_taxonomy, [game])
                except Exception as error:
                    save(failure, {"error": f"{type(error).__name__}: {error}"})
                    continue
                classifications.extend(result.classifications)
                preferred.extend(result.preferred_game_ids)
                screened.append(game)
            games = (catalog_games if construction == "both" else []) + screened
            selection = GameSelection(classifications=classifications, preferred_game_ids=preferred)
            save(run_dir / "02_games/result.json", selection.model_dump(mode="json"))
            save(run_dir / "catalog.json", games)
        by_id = {g["game_id"]: g for g in games}
        classifications = {row.game_id: row for row in selection.classifications}
        ids = selection.preferred_game_ids if selection_policy == "shortlist" else [
            row.game_id for row in selection.classifications
            if row.fit in {"direct", "parameter_variation", "rule_engine_mutation"}
        ]
        selected = [{**by_id[gid], "selection": classifications[gid].model_dump(mode="json")} for gid in ids]
        index = read(prior_index) if prior_index else {"implementations": []}

        def prior(batch):
            return prior_work(index, [g["game_id"] for g in batch])

        if selection_policy == "shortlist":
            opportunities = InterventionSelector(self.provider, run_dir, self.prompt_dir).select(
                behavior, taxonomy, selected, prior_work=prior(selected)
            )
        else:
            gathered = []
            catalog_selected = [g for g in selected if g.get("source_type") != "generated"]
            batches = [catalog_selected[i:i + intervention_batch_size]
                       for i in range(0, len(catalog_selected), intervention_batch_size)]
            batches.extend([g] for g in selected if g.get("source_type") == "generated")
            for number, batch in enumerate(batches):
                start = number * intervention_batch_size
                batch_dir = run_dir / "intervention_batches" / f"{start:04d}"
                failure = batch_dir / "failure.json"
                from_scratch = all(g.get("source_type") == "generated" for g in batch)
                if from_scratch and failure.exists():
                    continue
                try:
                    generated = InterventionSelector(self.provider, batch_dir, self.prompt_dir).select(
                        behavior, taxonomy, batch, require_game_coverage=True, prior_work=prior(batch)
                    )
                except Exception as error:
                    if not from_scratch:
                        raise
                    save(failure, {"games": [g["game_id"] for g in batch],
                                   "error": f"{type(error).__name__}: {error}"})
                    continue
                gathered.extend(generated.opportunities)
            if len({o.id for o in gathered}) != len(gathered):
                raise ValueError("Duplicate opportunity IDs across batches; preserve unique game-specific IDs")
            opportunities = InterventionSelection(opportunities=gathered)
            save(run_dir / "03_interventions/result.json", opportunities.model_dump(mode="json"))
        accepted = [
            o
            for o in opportunities.opportunities
            if o.status == "intervention" and o.confidence >= minimum_confidence
        ]
        save(run_dir / "design_provenance.json", {
            o.id: ({**by_id[o.game]["provenance"], "behavior_definition": behavior}
                   if by_id[o.game].get("source_type") == "generated" else
                   {"source_type": "catalog", "source_game": o.game,
                    "mutation_intervention": o.model_dump(mode="json")})
            for o in opportunities.opportunities
        })
        save(
            run_dir / "implementation_selection.json",
            {
                "minimum_confidence": minimum_confidence,
                "accepted": [o.id for o in accepted],
                "excluded": [o.id for o in opportunities.opportunities if o not in accepted],
            },
        )
        result = {"status": "designed", "evaluations_run": False, "accepted_interventions": len(accepted)}
        if not accepted:
            result["status"] = "no_accepted_interventions"
            save(run_dir / "run.json", result)
            return result
        if stop_after == "implementation":
            workspace, _ = prepare_implementation(run_dir, behavior, accepted, selected, self.game_root,
                                                   require_effect_contract=generic_shadow, opponent_backend=opponent_backend)
            if agent is None:
                result.update(status="awaiting_implementation_agent", workspace=str(workspace))
            else:
                manifest = implement(workspace, agent)
                result["status"] = (
                    "implemented"
                    if all(e["status"] == "implemented" for e in manifest["implementations"])
                    else "implementation_blocked"
                )
        save(run_dir / "run.json", result)
        return result
