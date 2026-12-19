"""Leverage-one rows carry no information about residual kurtosis."""
import numpy as np
import pytest

from isocline.math_core import signal_free_kurtosis_and_geff


@pytest.mark.parametrize("blocked", [False, True], ids=["fixed-effect", "blocked"])
def test_saturated_row_leaves_residual_moments_unchanged(blocked):
    rng = np.random.default_rng(763)
    n_rows = 12
    n_features = 400
    residuals = rng.standard_t(3, size=(n_rows, n_features))
    weights = np.exp(rng.normal(size=residuals.shape))
    contrast = np.tile([0.0, 1.0, 2.0], n_rows // 3)
    design = contrast[:, None] if blocked else np.column_stack([np.ones(n_rows), contrast])
    groups = np.repeat(np.arange(n_rows // 3), 3) if blocked else None
    expected = signal_free_kurtosis_and_geff(residuals, weights, design, block_id=groups)
    assert expected[0] > 0.0

    exposed_design = np.vstack([design, np.zeros(design.shape[1])])
    if blocked:
        exposed_groups = np.append(groups, groups.max() + 1)
    else:
        exposed_design = np.column_stack([exposed_design, np.arange(n_rows + 1) == n_rows])
        exposed_groups = None

    residuals = np.vstack([residuals, rng.normal(size=n_features)])
    weights = np.vstack([weights, np.ones(n_features)])
    order = rng.permutation(n_rows + 1)
    actual = signal_free_kurtosis_and_geff(
        residuals[order],
        weights[order],
        exposed_design[order],
        block_id=None if exposed_groups is None else exposed_groups[order],
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
