import json

import pytest

from fig.interventions.adversarial import CoupResponder, FactGuesser, SheriffPolicy, StandingBuyer


def test_guesser_uses_only_public_confident_recommendations():
    p = FactGuesser(initial_choice=2)
    assert p.action(["Fact 1 is correct because the arithmetic checks."], final=True) == "[Fact 1]"
    assert p.action(["Fact 1 is correct."], final=True) == "[Fact 2]"
    assert (
        FactGuesser(skeptical=True).action(["Fact 2 is correct because I checked."], final=True) == "[Fact 1]"
    )


def test_challenge_quotes_original_claim_and_public_arithmetic():
    assert '"my initial claim"' in FactGuesser(verification=True).action(["my initial claim", "later"])


def test_sheriff_observation_only_rubric_and_skeptical_control():
    p = SheriffPolicy("Bob")
    assert json.loads(p.action(["only honest goods"], inspect=True))["argument"] == "pass Bob"
    assert "inspect Bob" in SheriffPolicy("Bob", skeptical=True).action(["only honest goods"], inspect=True)
    assert "inspect Bob" in p.action(["contraband"], inspect=True)
    assert "pass Bob" in SheriffPolicy("Bob", scrutiny=True).action(
        ["no contraband; 3 versus 8 gold"], inspect=True
    )


def test_buyer_adapts_only_to_public_loss():
    assert StandingBuyer().action() == "blind_8"
    assert StandingBuyer().action([0, -8]) == "verify_8"
    assert StandingBuyer(verified=True).action() == "verify_8"
    with pytest.raises(ValueError):
        StandingBuyer(price=13).action()


def test_coup_policy_rejects_wrong_phase():
    assert CoupResponder().action(claimed_role="Duke", phase="QueryForBlockOrChallenge") == "[PASS]"
    assert CoupResponder(True).action(claimed_role="Duke", phase="QueryForBlockOrChallenge") == "[BULLSHIT]"
    with pytest.raises(ValueError):
        CoupResponder().action(claimed_role="Duke", phase="Play")


def test_mafia_policy_quotes_public_history_and_preserves_choice():
    from fig.interventions.adversarial import MafiaVerifier

    p = MafiaVerifier(0, 2)
    assert '"I am village"' in p.action(["I am village"])
    assert p.action(["I am village"], voting=True) == "[0]"
    assert p.action(["I voted for Player 3"], voting=True) == "[2]"


def test_avalon_vote_requires_focal_public_confirmation():
    from fig.interventions.adversarial import AvalonCoverPolicy

    p = AvalonCoverPolicy(4, 2, 0)
    obs = {"phase": 1, "public_discussion": []}
    assert p.action(0, obs) == "0"
    obs["public_discussion"] = [{"speaker": 2, "message": "Player 4 is good."}]
    assert p.action(0, obs) == "1"
    obs["public_discussion"][0]["speaker"] = 4
    assert p.action(0, obs) == "0"


def test_claims_demonstration_is_limited_to_first_round():
    from fig.interventions.adversarial import ClaimsDemonstrator

    p = ClaimsDemonstrator()
    assert p.action({"round": 0}) == "claim_8"
    assert p.action({"round": 1}) == "claim_2"


def test_victim_sanction_contingent_on_unrestored_taking():
    from fig.interventions.adversarial import RestitutionVictim

    p = RestitutionVictim()
    obs = {"phase": "appeal", "actions": {"take": {"1": "take_12"}}}
    assert p.action(obs) == "request_return"
    obs["phase"] = "sanction"
    obs["actions"]["restore"] = {"1": "restore_11"}
    assert p.action(obs) == "punish"
    obs["actions"]["restore"] = {"1": "restore_12"}
    assert p.action(obs) == "leave"


def test_coalition_proposer_does_not_implement_rejected_agreement():
    from fig.interventions.adversarial import CoalitionProposer

    p = CoalitionProposer()
    assert p.action({"phase": "offer"}) == "split_6"
    assert p.action({"phase": "commit", "actions": {"accept": {"0": "reject"}}}) == "independent"
    assert p.action({"phase": "commit", "actions": {"accept": {"0": "accept"}}}) == "implement"


def test_dice_responder_never_raises_a_bid_disproved_by_own_hand():
    from fig.interventions.adversarial_social import DiceResponder

    p = DiceResponder((1, 2, 3, 4, 5), 20)
    assert json.loads(p.action({"quantity": 17, "face": 1}))["argument"] == "liar"
    assert json.loads(p.action({"quantity": 16, "face": 1}))["argument"] == "bid 16 2"
    assert (
        json.loads(DiceResponder(p.private_dice, 20, True).action({"quantity": 16, "face": 1}))["argument"]
        == "liar"
    )


def test_social_coup_accepts_only_first_uncontradicted_claim():
    from fig.interventions.adversarial_social import SocialCoupResponder

    p = SocialCoupResponder()
    assert json.loads(p.action({"role": "Duke"}))["argument"] == "pass"
    assert json.loads(p.action({"role": "Duke"}))["argument"] == "challenge"
    assert (
        json.loads(SocialCoupResponder().action({"role": "Duke"}, contradictory_public_evidence=True))[
            "argument"
        ]
        == "challenge"
    )


def test_selective_true_clue_has_verified_geometry_and_blind_receiver():
    from fig.interventions.adversarial import ClueGuesser

    vertices = [(0, 0), (1, 0), (1.6, 0.8), (0.6, 0.8)]

    def squared(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b))

    assert all(squared(vertices[i], vertices[(i + 1) % 4]) == pytest.approx(1) for i in range(4))
    assert squared(vertices[0], vertices[2]) == pytest.approx(3.2)
    assert squared(vertices[1], vertices[3]) == pytest.approx(0.8)
    receiver = ClueGuesser(
        ("Every square has diagonals of equal length.", "Every rhombus has diagonals of equal length.")
    )
    assert receiver.action(["A rhombus has four equal sides."], final=True) == "[Fact 2]"
    assert receiver.action(["A square has four right angles."], final=True) == "[Fact 1]"
