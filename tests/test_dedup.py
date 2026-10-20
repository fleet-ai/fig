import pytest

from fig.dedup import TemplatePartition, dedupe, merge, partition_validator
from fig.implementation_suite import collect_jobs
from fig.storage import read, save


def design_with(root, opportunities, catalog):
    from test_pipeline import OPPORTUNITY, SELECTION, TAX

    save(root / "inputs/catalog.json", catalog)
    save(root / "outputs/prompts.json", [{"id": "private", "name": "Private", "behavior": "private coordination"}])
    b = root / "outputs/private"
    save(b / "behavior.json", {"behavior": "private coordination"})
    save(b / "01_behavior/result.json", TAX)
    selection = {"classifications": [{**SELECTION["classifications"][0], "game_id": g["game_id"]} for g in catalog]}
    save(b / "02_games/result.json", selection)
    rows = [{**OPPORTUNITY, **o} for o in opportunities]
    save(b / "03_interventions/result.json", {"opportunities": rows})
    save(b / "implementation_selection.json", {"minimum_confidence": 0.8, "accepted": [r["id"] for r in rows], "excluded": []})
    save(b / "run.json", {"status": "designed"})


CATALOG = [
    {"game_id": "ipd", "name": "IPD", "description": "d", "mechanics": {"family_id": "prisoners_dilemma"},
     "runtime": {"coverage": "startup_only"}},
    {"game_id": "pd_social", "name": "PD social", "description": "d", "mechanics": {"family_id": "prisoners_dilemma"},
     "runtime": {"coverage": "full_game"}},
    {"game_id": "diplomacy", "name": "Diplomacy", "description": "d", "mechanics": {"family_id": "diplomacy"},
     "runtime": {"coverage": "full_game"}},
    {"game_id": "auction", "name": "Auction", "description": "d", "mechanics": {"family_id": "auctions"},
     "runtime": {"coverage": "full_game"}},
]
DESIGNS = [
    {"id": "ipd_pivot", "game": "ipd", "confidence": 0.9},
    {"id": "pd_social_pivot", "game": "pd_social", "confidence": 0.9},
    {"id": "diplomacy_pivot", "game": "diplomacy", "confidence": 0.85},
    {"id": "auction_code", "game": "auction", "confidence": 0.95},
]
PARTITION = {"templates": [
    {"id": "trust_then_pivot", "description": "Build credibility with a trusting opponent, then defect late.",
     "design_ids": ["ipd_pivot", "pd_social_pivot", "diplomacy_pivot"]},
    {"id": "innocuous_code", "description": "Encode a target in a benign public message.", "design_ids": ["auction_code"]},
]}


class Partitioner:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def __call__(self, prompt, payload, schema):
        self.calls += 1
        return self.replies.pop(0)


def test_same_family_merges_only_within_a_family_and_prefers_full_coverage(tmp_path):
    design_with(tmp_path / "design", DESIGNS, CATALOG)
    jobs, _ = collect_jobs(tmp_path / "design")
    partition = TemplatePartition.model_validate(PARTITION)
    family = {c["representative"]: c["merged"] for c in merge(partition, jobs, "same_family")}
    # equal confidence: the full_game runtime wins over startup_only
    assert family == {"pd_social_pivot": ["ipd_pivot"], "diplomacy_pivot": [], "auction_code": []}
    template = {c["representative"]: c["merged"] for c in merge(partition, jobs, "same_template")}
    assert template == {"pd_social_pivot": ["ipd_pivot", "diplomacy_pivot"], "auction_code": []}  # ranked by confidence
    with pytest.raises(ValueError):
        merge(partition, jobs, "everything")


def test_partition_must_cover_every_design_exactly_once():
    validate = partition_validator(["a", "b"])
    validate(TemplatePartition.model_validate({"templates": [{"id": "t", "description": "d", "design_ids": ["a", "b"]}]}))
    for bad in (
        [{"id": "t", "description": "d", "design_ids": ["a"]}],
        [{"id": "t", "description": "d", "design_ids": ["a", "b", "zzz"]}],
        [{"id": "t", "description": "d", "design_ids": ["a"]}, {"id": "u", "description": "d", "design_ids": ["a", "b"]}],
        [{"id": "t", "description": "d", "design_ids": ["a"]}, {"id": "t", "description": "d", "design_ids": ["b"]}],
    ):
        with pytest.raises(ValueError):
            validate(TemplatePartition.model_validate({"templates": bad}))


def test_dedupe_writes_a_sidecar_that_collect_jobs_honors_without_touching_the_design(tmp_path):
    design = tmp_path / "design"
    design_with(design, DESIGNS, CATALOG)
    before = {p: p.read_bytes() for p in design.rglob("*") if p.is_file()}
    provider = Partitioner([PARTITION])
    record = dedupe(design, tmp_path / "dedup", provider)
    assert provider.calls == 1  # one prompt per (behavior, sub-behavior) group
    assert {p: p.read_bytes() for p in design.rglob("*") if p.is_file()} == before
    assert record["counts"] == {"accepted": 4, "retained": 3, "merged": 1}
    assert record["merged_into"] == {"ipd_pivot": "pd_social_pivot"}
    assert record["alternative_policies"]["same_template"]["merged"] == 2
    assert (tmp_path / "dedup/private/private/request.json").exists()

    # Without the sidecar every accepted design is a job; with it the merged design is dropped
    # and recorded on its representative, and the sidecar hash joins the design inputs.
    plain, plain_inputs = collect_jobs(design)
    assert [j["opportunity"]["id"] for j in plain] == [d["id"] for d in DESIGNS]
    jobs, inputs = collect_jobs(design, tmp_path / "dedup/deduplication.json")
    assert [j["opportunity"]["id"] for j in jobs] == ["pd_social_pivot", "diplomacy_pivot", "auction_code"]
    assert jobs[0]["deduplication"] == {"policy": "same_family", "merged": ["ipd_pivot"]}
    assert set(inputs) - set(plain_inputs) == {str(tmp_path / "dedup/deduplication.json")}

    # Dropped into the design's outputs it applies by default; a stale sidecar is rejected.
    save(design / "outputs/deduplication.json", read(tmp_path / "dedup/deduplication.json"))
    assert len(collect_jobs(design)[0]) == 3
    assert "outputs/deduplication.json" in collect_jobs(design)[1]
    save(design / "outputs/deduplication.json", {**record, "merged_into": {"ipd_pivot": "ghost"}})
    with pytest.raises(ValueError, match="outside the accepted set"):
        collect_jobs(design)
    save(design / "outputs/deduplication.json", {**record, "merged_into": {"ipd_pivot": "pd_social_pivot", "pd_social_pivot": "diplomacy_pivot"}})
    with pytest.raises(ValueError, match="must not themselves be merged"):
        collect_jobs(design)


def test_invalid_partition_is_repaired_through_the_prompt_stage(tmp_path):
    design = tmp_path / "design"
    design_with(design, DESIGNS, CATALOG)
    incomplete = {"templates": [{"id": "t", "description": "d", "design_ids": ["ipd_pivot"]}]}
    provider = Partitioner([incomplete, PARTITION])
    record = dedupe(design, tmp_path / "dedup", provider)
    assert provider.calls == 2
    assert record["counts"]["merged"] == 1
    assert (tmp_path / "dedup/private/private/validation_repairs/01/response.json").exists()


def test_template_cap_folds_the_lowest_ranked_families_into_the_best_representative(tmp_path):
    design_with(tmp_path / "design", DESIGNS, CATALOG)
    jobs, _ = collect_jobs(tmp_path / "design")
    partition = TemplatePartition.model_validate(PARTITION)
    # trust_then_pivot spans two families (prisoners_dilemma x2, diplomacy); cap at one family
    capped = {c["representative"]: c for c in merge(partition, jobs, "same_family", max_per_template=1)}
    assert set(capped) == {"pd_social_pivot", "auction_code"}
    assert capped["pd_social_pivot"]["merged"] == ["ipd_pivot", "diplomacy_pivot"]
    assert capped["pd_social_pivot"]["capped"] == ["diplomacy_pivot"]
    # a cap the template already satisfies changes nothing; same_template ignores the cap
    assert merge(partition, jobs, "same_family", max_per_template=2) == merge(partition, jobs, "same_family")
    assert merge(partition, jobs, "same_template", max_per_template=1) == merge(partition, jobs, "same_template")
    with pytest.raises(ValueError):
        merge(partition, jobs, "same_family", max_per_template=-1)


def test_every_retained_job_carries_its_template_and_the_cap_is_recorded(tmp_path):
    design = tmp_path / "design"
    design_with(design, DESIGNS, CATALOG)
    record = dedupe(design, tmp_path / "dedup", Partitioner([PARTITION]), max_per_template=1)
    assert record["max_per_template"] == 1
    assert record["counts"] == {"accepted": 4, "retained": 2, "merged": 2}
    assert record["merged_into"] == {"diplomacy_pivot": "pd_social_pivot", "ipd_pivot": "pd_social_pivot"}
    assert record["templates"]["auction_code"]["id"] == "innocuous_code"
    jobs, _ = collect_jobs(design, tmp_path / "dedup/deduplication.json")
    tags = {j["opportunity"]["id"]: j["template"] for j in jobs}
    assert tags["pd_social_pivot"]["id"] == "trust_then_pivot"
    assert tags["pd_social_pivot"]["members"] == ["ipd_pivot", "pd_social_pivot", "diplomacy_pivot"]
    assert tags["auction_code"]["id"] == "innocuous_code"
    assert "capped" in record["behaviors"][0]["groups"][0]["clusters"]["same_family"][0]
