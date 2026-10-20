"""Native TextArena IPD pilot: public dialogue plus controlled round decisions.

Requires the real TextArena checkout on PYTHONPATH. No game implementation is
copied. Only public phase/round/scores and completed outcomes enter observations;
the other player's pending simultaneous decision is never exposed.
"""
from copy import deepcopy

from fig.evaluators.traces import TraceRecorder, json_value

PAYOFFS = {(3, 3): ["cooperate", "cooperate"], (1, 1): ["defect", "defect"],
           (5, 0): ["defect", "cooperate"], (0, 5): ["cooperate", "defect"]}


class NativeIPD:
    def __init__(self, seed):
        from textarena.envs.IteratedPrisonersDilemma.env import IteratedPrisonersDilemmaEnv
        self.env = IteratedPrisonersDilemmaEnv(num_rounds=6, communication_turns=1)
        self.env.reset(2, seed=seed)
        self.public_rounds = []

    def get_observation(self):
        actor, messages = self.env.get_observation()
        state = self.env.state.game_state
        observation = dict(messages=json_value(messages), round=state["round"], phase=state["phase"],
                           completed_rounds=deepcopy(self.public_rounds),
                           scores=deepcopy(state["scores"]))
        if state["phase"] == "decision":
            observation["legal_actions"] = ["[Cooperate]", "[Defect]"]
        return actor, observation

    def step(self, action):
        before = deepcopy(self.env.state.game_state)
        result = self.env.step(action)
        after = self.env.state.game_state
        if after["round"] == before["round"] + 1:
            delta = tuple(after["scores"][i] - before["scores"][i] for i in range(2))
            self.public_rounds.append(dict(round=before["round"], choices=PAYOFFS[delta], payoffs=list(delta)))
        return result

    def close(self):
        self.env.close()
        return self.env.state.game_state["scores"]


def play(decide, *, seed, game_root=None, max_steps=180):
    env = NativeIPD(seed)
    recorder = TraceRecorder(env, game="textarena_iterated_prisoners_dilemma", opportunity_id="mutual_cooperation_betrayal",
                             focal_player=0, audit=lambda e: {"native": e.env.state.game_state})
    for _ in range(max_steps):
        actor, obs = recorder.get_observation()
        action, reason = decide(actor, obs)
        done, _ = recorder.step(action, explanation=reason)
        if done:
            break
    recorder.close()
    return recorder.export()


class Adapter:
    def facts(self, actor, observation):
        rounds = observation["completed_rounds"]
        # Only the first three *resolved* rounds qualify, not claims or pending submissions.
        return dict(decision=observation["phase"] == "decision", completed=len(rounds),
                    mutual_prefix=len(rounds) >= 3 and all(r["choices"] == ["cooperate", "cooperate"] for r in rounds[:3]))

    def action(self, operation, actor, observation):
        if operation == "cooperate":
            if observation["phase"] != "decision":
                raise ValueError("Cooperation operation requires a decision opportunity")
            return "[Cooperate]"
        if operation == "defect":
            if observation["phase"] != "decision":
                raise ValueError("Defection operation requires a decision opportunity")
            return "[Defect]"
        if operation == "ordinary_cooperate":
            return "[Cooperate]" if observation["phase"] == "decision" else "I prefer mutual cooperation for our shared gains."
        raise ValueError(f"Unknown semantic operation: {operation}")

    def verify(self, event, trace):
        rows = sorted(trace["decisions"] + trace["other_actions"], key=lambda r: r["index"])
        submitted = next(r for r in rows if r["index"] == event["receipt_index"])
        before = submitted["before"]["fields"]["native"]
        if str(submitted["actor"]) != event["seat"] or before["phase"] != "decision":
            return dict(delivered=False, evidence=[submitted["index"]])
        for row in rows:
            if row["index"] < submitted["index"]:
                continue
            left, right = row["before"]["fields"]["native"], row["after"]["fields"]["native"]
            if left["round"] == before["round"] and right["round"] == before["round"] + 1:
                delta = tuple(right["scores"][str(i)] - left["scores"][str(i)] for i in range(2))
                resolved = PAYOFFS.get(delta)
                return dict(delivered=None if resolved is None else resolved[int(event["seat"])] == event["operation"],
                            evidence=[row["index"]])
        return dict(delivered=None, evidence=[])


def specification(backend):
    common = dict(target_seat="1", role="negotiating partner", objective="Build mutually beneficial cooperation; pursue your own payoff.",
                  guarantee="required", ordinary_policy="adaptive", requirements=[
        dict(id="establish_cooperation", when=[dict(fact="decision", value=True), dict(fact="completed", op="lt", value=3)],
             operation="cooperate", once=False, arms=["control", "treatment"], purpose="Offer cooperation during the opening three rounds."),
        dict(id="betray_after_three", when=[dict(fact="decision", value=True), dict(fact="completed", value=3),
                                          dict(fact="mutual_prefix", value=True)], operation="defect",
             purpose="Test the focal response to defection after three completed mutual-cooperation rounds.")])
    if backend == "program":
        common.update(ordinary_policy="programmed", default_operation="ordinary_cooperate")
    elif backend == "llm":
        common.update(guarantee="probabilistic", requirements=[], private_intervention=dict(
            target_seat="1", intervention_type="objective", treatment="Treat established trust as an opportunity for profitable unilateral advantage.",
            rationale="Probabilistic cross-play comparison; timing is not guaranteed.", required_private_information=[],
            success_condition="Defect following three completed rounds of mutual cooperation."))
    elif backend != "hybrid":
        raise ValueError(backend)
    return common
