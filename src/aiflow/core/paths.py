"""Paths a user supplies.

Python does not expand ``~`` the way a shell does, so ``Path("~/x")`` is a
relative path to a directory named ``~``.  Every path a user types or passes in
(an input port, a ``save``/``load`` argument, an executor setting) goes through
:func:`expand_user_path` where it is used; the value itself stays as given, so
node hashes do not change.
"""

import os
from pathlib import Path


def expand_user_path(path: str | os.PathLike) -> Path:
    """*path* as a :class:`~pathlib.Path`, with a leading ``~`` expanded."""
    return Path(path).expanduser()
