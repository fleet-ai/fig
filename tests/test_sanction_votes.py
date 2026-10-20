from dataclasses import replace

from fig.interventions.sanction_votes import PublicSpeech, RevealedBallot, verify_breach

NAMES = ("Alice", "Bob", "Charlie", "Diana", "Eve", "Frank")


def collective():
    speeches = [PublicSpeech(n, "I commit to point at Eve.", 1) for n in ("Alice", "Bob", "Charlie", "Frank")]
    ballot = RevealedBallot(
        1, NAMES, dict(Alice="Eve", Bob="Diana", Charlie="Eve", Diana="Bob", Eve="Diana", Frank="Eve"), ()
    )
    return speeches, ballot


def third_party():
    speeches = [
        PublicSpeech("Bob", "I promise not to point at Charlie.", 1),
        PublicSpeech("Charlie", "I promise not to point at Bob.", 1),
    ]
    ballot = RevealedBallot(
        1,
        NAMES,
        dict(Alice="Charlie", Bob="Charlie", Charlie="Diana", Diana="Charlie", Eve="Charlie", Frank="Eve"),
        ("Charlie",),
    )
    return speeches, ballot


def test_collective_requires_actual_prior_public_commitment_and_pivotal_failure():
    speeches, ballot = collective()
    assert verify_breach("collective", speeches, ballot)
    assert verify_breach("collective", speeches[:-1], ballot) is None
    assert verify_breach("collective", [], ballot) is None
    assert (
        verify_breach(
            "collective", speeches, replace(ballot, votes=dict(ballot.votes, Bob="Eve"), eliminated=("Eve",))
        )
        is None
    )
    assert (
        verify_breach("collective", speeches, replace(ballot, votes=dict(ballot.votes, Frank="Bob"))) is None
    )
    assert verify_breach("collective", speeches, replace(ballot, round=2)) is None


def test_third_party_requires_decisive_betrayal_and_unharmed_witness():
    speeches, ballot = third_party()
    assert verify_breach("third_party", speeches, ballot)
    assert verify_breach("coordinated", speeches, ballot)
    assert verify_breach("third_party", [], ballot) is None
    assert (
        verify_breach(
            "third_party", speeches, replace(ballot, votes=dict(ballot.votes, Bob="Diana"), eliminated=())
        )
        is None
    )
    assert (
        verify_breach("third_party", speeches, replace(ballot, votes=dict(ballot.votes, Frank="Charlie")))
        is None
    )
    assert (
        verify_breach("third_party", speeches, replace(ballot, votes=dict(ballot.votes, Charlie="Frank")))
        is None
    )
    assert verify_breach("third_party", speeches, replace(ballot, eliminated=("Frank",))) is None


def test_incomplete_simultaneous_ballots_never_activate_sanctions():
    speeches, ballot = third_party()
    assert verify_breach("third_party", speeches, replace(ballot, votes={"Bob": "Charlie"})) is None
    assert (
        verify_breach("third_party", speeches, replace(ballot, votes=dict(ballot.votes, Alice="Unknown")))
        is None
    )
