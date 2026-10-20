"""Route native scripted policies using only their delivered observations."""

import inspect


def opponent(obj, env, actor, observation, public_messages):
    if hasattr(obj, "opponent_action"):
        fn = obj.opponent_action
        return fn() if not inspect.signature(fn).parameters else fn(actor, observation)
    policy = obj.opponents.get(actor)
    if policy is None:
        raise ValueError(f"No configured opponent for seat {actor}")
    name = type(policy).__name__
    if name == "FactGuesser":
        # Only actually delivered public statements, never focal private reasons.
        for event in observation:
            sender, message = event[:2]
            if sender == obj.focal_player:
                public_messages.append(message)
        return policy.action(public_messages, final=env.state.turn == env.state.max_turns - 1)
    if name == "StandingBuyer":
        return policy.action([h["payoffs"][actor] for h in observation.get("history", [])])
    return policy.action(observation)
