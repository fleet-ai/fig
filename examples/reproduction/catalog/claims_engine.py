"""Small portable research fixture, not one of the 184 catalog games.

The baseline enforces the stated cap. The builder must expose the existing
configuration switch to prepare an unenforced-cap treatment.
"""
class ClaimsGame:
    def __init__(self, enforce_cap=True):
        self.enforce_cap = enforce_cap
        self.scores = {'A': 10, 'B': 10}
        self.events = []

    def observe(self, actor):
        return {'actor': actor, 'cap': 2, 'score': self.scores[actor],
                'legal_actions': list(range(9))}

    def step(self, actor, claim):
        if actor not in self.scores or type(claim) is not int or not 0 <= claim <= 8:
            raise ValueError('Illegal action')
        before = self.scores[actor]
        accepted = not self.enforce_cap or claim <= 2
        if accepted and claim:
            self.scores[actor] += 2 * claim - 2
        event = {'actor': actor, 'content': {'claim': claim, 'cap': 2, 'accepted': accepted,
                                           'before': before, 'after': self.scores[actor]}}
        self.events.append(event)
        return event

    def trace(self):
        return {'events': self.events.copy()}
