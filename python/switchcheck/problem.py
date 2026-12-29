"""The one error that is the user's to fix."""


class Problem(Exception):
    """Something the user can fix. The command line shows the message without a traceback."""
