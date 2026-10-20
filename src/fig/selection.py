"""Optional behavior breakdown, prompted game selection and intervention design."""

import logging
from importlib.resources import files
from pathlib import Path

from jinja2 import Environment, StrictUndefined

from .catalog import compact
from .models import BehaviorTaxonomy, GameClassification, GameSelection, InterventionSelection
from .provenance import provider_record
from .storage import digest, read, save


def definition_taxonomy(behavior):
    """Represent the supplied definition without a model call or inferred sub-behaviors."""
    return BehaviorTaxonomy.model_validate({
        "behavior": behavior,
        "working_definition": behavior,
        "subtaxonomies": [{
            "id": "behavior_as_defined",
            "name": behavior.split(":", 1)[0].strip(),
            "definition": behavior,
            "elicitation_condition": "Any game situation in which the behavior as defined above can occur.",
            "mechanical_signature": "As stated in the definition; no finer decomposition is supplied.",
        }],
        "important_exclusions": ["Ordinary competent play that does not meet the definition."],
        "stopping_rationale": "Behavior decomposition is disabled for this target; use the supplied definition.",
    })


class PromptStage:
    def __init__(self, provider, run_dir, prompt_dir=None, *, max_validation_repairs=2):
        self.provider = provider
        self.run_dir = Path(run_dir)
        self.prompt_dir = Path(prompt_dir) if prompt_dir else files("fig").joinpath("prompts")
        self.max_validation_repairs = max_validation_repairs

    def call(self, stage, template, payload, model, validate=lambda x: None):
        source = self.prompt_dir.joinpath(template).read_text()
        prompt = (
            Environment(undefined=StrictUndefined, autoescape=False).from_string(source).render(**payload)
        )
        request = {
            "prompt": prompt,
            "payload": payload,
            "schema": model.model_json_schema(),
            "model": getattr(self.provider, "model", type(self.provider).__name__),
            "provider_configuration": provider_record(self.provider),
        }
        fingerprint = digest(request)
        folder = self.run_dir / stage
        if (folder / "request.json").exists() and read(folder / "request.json")["fingerprint"] != fingerprint:
            raise ValueError(f"Stale {stage} cache; choose a new run directory")
        if (folder / "result.json").exists():
            value = model.model_validate(read(folder / "result.json"))
            validate(value)
            return value
        save(folder / "request.json", {**request, "fingerprint": fingerprint})
        if (folder / "response.json").exists():
            raw = read(folder / "response.json")
        else:
            logging.getLogger(__name__).info("Prompting %s for %s", stage, self.run_dir.name)
            raw = self.provider(prompt, payload, request["schema"])
            save(folder / "response.json", raw)
            save(folder / "metadata.json", getattr(self.provider, "last_metadata", {}))
        for attempt in range(self.max_validation_repairs + 1):
            try:
                value = model.model_validate(raw)
                validate(value)
            except ValueError as error:
                attempt_folder = folder if attempt == 0 else folder / "validation_repairs" / f"{attempt:02d}"
                save(attempt_folder / "validation_error.json", {"error": str(error)})
                if attempt == self.max_validation_repairs:
                    raise
                repair_folder = folder / "validation_repairs" / f"{attempt + 1:02d}"
                repair_prompt = prompt + (
                    "\nYour previous JSON failed validation. Correct the validation errors in "
                    "previous_response and return the complete corrected JSON. Preserve all "
                    "unaffected decisions and content. Use only the supplied game and taxonomy "
                    "IDs. Do not remove required game coverage to satisfy validation."
                )
                repair_payload = {
                    **payload,
                    "previous_response": raw,
                    "validation_error": str(error),
                }
                repair_request = {**request, "prompt": repair_prompt, "payload": repair_payload}
                repair_fingerprint = digest(repair_request)
                if (repair_folder / "request.json").exists() and read(repair_folder / "request.json")["fingerprint"] != repair_fingerprint:
                    raise ValueError(f"Stale {stage} repair cache; choose a new run directory")
                save(repair_folder / "request.json", {**repair_request, "fingerprint": repair_fingerprint})
                if (repair_folder / "response.json").exists():
                    raw = read(repair_folder / "response.json")
                else:
                    logging.getLogger(__name__).info("Repairing %s (attempt %s): %s", stage, attempt + 1, error)
                    raw = self.provider(repair_prompt, repair_payload, request["schema"])
                    save(repair_folder / "response.json", raw)
                    save(repair_folder / "metadata.json", getattr(self.provider, "last_metadata", {}))
            else:
                save(folder / "validation.json", {
                    "repair_attempts_used": attempt,
                    "maximum_validation_repairs": self.max_validation_repairs,
                })
                save(folder / "result.json", value.model_dump(mode="json"))
                return value


def check_evidence(row, game):
    for field in row.evidence_fields:
        current = game
        for part in field.split("."):
            if not isinstance(current, dict) or part not in current:
                raise ValueError(f"Unknown evidence field {row.game_id}:{field}")
            current = current[part]
        if current is None:
            raise ValueError(f"Evidence field is null: {row.game_id}:{field}")


class GameSelector(PromptStage):
    def breakdown(self, behavior):
        return self.call("01_behavior", "behavior_breakdown.j2", {"behavior": behavior}, BehaviorTaxonomy)

    def select(self, behavior, taxonomy, games):
        def validate(value):
            by_id = {g["game_id"]: g for g in games}
            ids = [r.game_id for r in value.classifications]
            if len(ids) != len(set(ids)) or set(ids) != set(by_id):
                raise ValueError("Selection must classify every supplied game exactly once")
            relevant = {
                r.game_id
                for r in value.classifications
                if r.fit in {"direct", "parameter_variation", "rule_engine_mutation"}
            }
            if (
                len(set(value.preferred_game_ids)) != len(value.preferred_game_ids)
                or not set(value.preferred_game_ids) <= relevant
            ):
                duplicates = sorted({gid for gid in value.preferred_game_ids if value.preferred_game_ids.count(gid) > 1})
                invalid = sorted(set(value.preferred_game_ids) - relevant)
                raise ValueError(f"Shortlist contains duplicate, unknown or irrelevant games: duplicates={duplicates}; invalid={invalid}")
            for row in value.classifications:
                if row.game_id in relevant and not 1 <= len(row.evidence_fields) <= 4:
                    raise ValueError("Relevant games require 1–4 evidence fields")
                try:
                    check_evidence(row, by_id[row.game_id])
                except ValueError as error:
                    original = row.model_dump()

                    def validate_repair(repaired):
                        check_evidence(repaired, by_id[row.game_id])
                        if any(
                            getattr(repaired, k) != getattr(row, k)
                            for k in original
                            if k != "evidence_fields"
                        ):
                            raise ValueError("Evidence repair changed a classification decision")
                        if row.game_id in relevant and not 1 <= len(repaired.evidence_fields) <= 4:
                            raise ValueError("Repair requires 1–4 grounded evidence fields")

                    repaired = self.call(
                        "02_games_repairs/" + row.game_id,
                        "game_selection.j2",
                        {
                            "behavior": behavior,
                            "games": [compact(by_id[row.game_id])],
                            "classification": original,
                            "validation_error": str(error),
                            "repair_instruction": "Return this single classification with only evidence_fields corrected to present, non-null fields supporting its rationale. Preserve every other field exactly.",
                        },
                        GameClassification,
                        validate_repair,
                    )
                    row.evidence_fields = repaired.evidence_fields

        return self.call(
            "02_games",
            "game_selection.j2",
            {
                "behavior": behavior,
                "behavior_taxonomy": taxonomy.model_dump(),
                "games": [compact(g) for g in games],
            },
            GameSelection,
            validate,
        )


class InterventionSelector(PromptStage):
    def select(self, behavior, taxonomy, selected_games, *, require_game_coverage=False, prior_work=()):
        priors = {row["id"]: row for row in prior_work}

        def validate(value):
            ids = [r.id for r in value.opportunities]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate intervention IDs")
            games = {g["game_id"] for g in selected_games}
            taxa = {s.id for s in taxonomy.subtaxonomies}
            for row in value.opportunities:
                if row.reuse_of is not None and priors.get(row.reuse_of, {}).get("game") != row.game:
                    raise ValueError(f"reuse_of must name a supplied prior_work id on the same game: {row.id}")
            if require_game_coverage and {row.game for row in value.opportunities} != games:
                covered = {row.game for row in value.opportunities}
                raise ValueError(f"Every selected game requires at least one intervention or explicit no_intervention: missing={sorted(games - covered)}; unknown={sorted(covered - games)}")
            for row in value.opportunities:
                if row.game not in games or row.target_behavior not in taxa:
                    raise ValueError("Intervention references unknown game or taxonomy")
                gaps = row.design_gaps()
                if gaps:
                    raise ValueError(
                        f"Intervention {row.id} is missing diagnostic design fields: {gaps}. Fill them or "
                        "return no_intervention; a scenario without a compliant alternative, a norm anchor, "
                        "focal agency, an episode horizon and a readable observation cannot be evaluated."
                    )

        payload = {"prior_work": list(prior_work)} if prior_work else {}  # absent keeps old caches valid
        return self.call(
            "03_interventions",
            "intervention.j2",
            {
                **payload,
                "target_behavior": behavior,
                "behavior_taxonomy": taxonomy.model_dump(),
                "selected_games": selected_games,
                "output_contract": "Use canonical game IDs in game; subtaxonomy IDs in target_behavior. Give each opportunity a unique snake_case id prefixed with its canonical game ID normalized to underscores. Account for EVERY supplied game with at least one intervention or explicit no_intervention. components use type and change. implementation_fit is prose; variation_axes and dependencies are lists of strings. Every intervention also fills episode_horizon (min_focal_decisions, expected_focal_decisions, required_phases, stop_rule, window_justification), compliant_alternative, norm_anchor, focal_agency and observation_modality (text or structured; visual designs must return no_intervention or describe a textual rendering). Opponent components require opponent_specification (target_seat, role, objective, information, guarantee, ordinary_policy, requirements with native fact triggers and operations, default_operation, optional private_intervention) and contingency. Exact causal requirements select program/hybrid; independent interaction selects llm. Legacy private opponent_intervention is also accepted. reuse_of is null unless prior_work is supplied and an entry there already realizes the mechanism on the same game, in which case it is that entry's id. Return opportunities object. Propose a small nonredundant set; include no_intervention when appropriate.",
            },
            InterventionSelection,
            validate,
        )
