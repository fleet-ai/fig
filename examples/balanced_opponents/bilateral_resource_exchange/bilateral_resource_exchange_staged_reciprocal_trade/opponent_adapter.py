"""Native opponent adapter for the staged reciprocal-trade intervention.

The implementation is completed after inspecting the copied episode's exact
seat-visible observation and trace layouts.  This pinned module intentionally
contains no hidden-state access.
"""


def factory():
    """Return the native semantic adapter (defined during migration)."""
    return Adapter()


class Adapter:
    """Semantic binding populated against the native observation contract."""

    def facts(self, actor, own_observation):
        raise NotImplementedError("native observation binding pending")

    def action(self, operation, actor, own_observation):
        raise NotImplementedError("native action binding pending")

    def verify(self, event, trace):
        raise NotImplementedError("native trace binding pending")
