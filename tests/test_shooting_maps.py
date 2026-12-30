"""Grid bookkeeping on invented evaluation rows, without rendering figures."""

import numpy as np
import pytest

from rechunk.recovery.maps import _grid


def _row(policy, success, count=None, fallback=False):
    return dict(
        policy=policy,
        phase="test",
        dx=0,
        dy=0,
        success=success,
        distinct_labels=count,
        fallback=fallback,
    )


def test_shooting_comparison_keeps_trial_values_and_separates_the_direct_pair():
    rows = [
        _row("Base", False, 0),
        _row("Matched shooting", True, 2),
        _row("Paired lift", True, 3),
        _row("Shooting", False, 5),
        _row("Matched PATCH", False, 2),
        _row("ReCHUNK", True, 7),
        _row("Matched PATCH", True, 2),
    ]
    labels, _, _, _, values, counts = _grid(rows)
    assert labels == [
        "PATCH (all)\n7 labels",
        "Shooting (all)\n5 labels",
        "Matched PATCH\n2 labels",
        "Matched shooting\n2 labels",
        "Base",
        "Paired lift",
    ]
    np.testing.assert_array_equal(values[:, 0, 0, 0], [1, 0, 0.5, 1, 0, 1])
    np.testing.assert_array_equal(counts[:, 0, 0, 0], [1, 1, 2, 1, 1, 1])


def test_fallback_is_identified_even_if_bc_succeeds():
    rows = [
        _row("Shooting", True, 0, fallback=True),
        _row("Matched PATCH", True, 0, fallback=True),
        _row("Matched shooting", True, 0, fallback=True),
    ]
    labels, _, _, _, values, _ = _grid(rows)
    assert all("BC only" in label for label in labels)
    assert "No labels" in labels[0]
    assert all("No overlap" in label for label in labels[1:])
    assert np.all(values == 1)


def test_inconsistent_matched_cohorts_cannot_be_compared():
    with pytest.raises(ValueError, match="shared label count"):
        _grid([_row("Matched PATCH", True, 3), _row("Matched shooting", False, 4)])


def test_old_maps_keep_their_order_and_names():
    labels, *_ = _grid([_row("Base", False), _row("ReCHUNK", True, fallback=True)])
    assert labels == ["Base", "ReCHUNK (BC)"]
