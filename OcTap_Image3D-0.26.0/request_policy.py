"""Explicit image actions have their own immutable base-runtime profile."""


class IndependentPreferences:
    """Read through user preferences without changing the drawing preset."""

    ai_depth_quality = 'AUTO'
    ai_max_side = 1024
    ai_num_tokens = 0

    def __init__(self, preferences):
        object.__setattr__(self, '_preferences', preferences)

    def __getattr__(self, name):
        return getattr(self._preferences, name)

    def __setattr__(self, name, value):
        raise AttributeError('Independent action preferences are read-only')


def action_preferences(preferences, operation, *, explicit=False):
    if not explicit:
        return preferences
    if operation not in {'depth', 'background'}:
        raise ValueError('Only explicit depth and background actions use this profile')
    return IndependentPreferences(preferences)
