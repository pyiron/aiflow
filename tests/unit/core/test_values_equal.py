"""Contract of ``values_equal``: the one comparison of user values."""

import numpy as np
import pytest

from aiflow.core.ports import values_equal
from fixtures.nodes import Ambiguous

_SAME = np.arange(4)
_AMBIGUOUS = Ambiguous()


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (1, 1, True),
        (1, 2, False),
        ("a", "a", True),
        (None, None, True),
        (None, 0, False),
        ([1, 2], [1, 2], True),
        ([1, 2], [1, 3], False),
        # Same object: equal even where == has no truth value.
        (_SAME, _SAME, True),
        (_AMBIGUOUS, _AMBIGUOUS, True),
        # No truth value: not known to be equal, and never an exception.
        (np.arange(4), np.arange(4), False),
        (np.arange(4), None, False),
        (None, np.arange(4), False),
        (np.zeros((2, 2)), np.zeros((2, 2)), False),
        (Ambiguous(), Ambiguous(), False),
        (Ambiguous(), 3, False),
        (3, Ambiguous(), False),
    ],
)
def test_values_equal_never_raises_and_counts_an_undecidable_comparison_as_unequal(
    a, b, expected
):
    assert values_equal(a, b) is expected
