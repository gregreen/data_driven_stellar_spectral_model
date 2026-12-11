"""Tests for the Gaia XP input correction table and its inverse.

The correction maps a pre-correction first coefficient to a published one by
adding a bin-dependent constant.  The inverse is a partition of the *corrected*
axis; these tests pin down that partition, the approximation it makes in the
transition intervals, and that it agrees with GaiaXPy where GaiaXPy is defined.
"""

from __future__ import annotations

import numpy as np
import pytest

from ssm.xp_correction import (
    XP_KINDS,
    anti_correct,
    bin_index,
    correct,
    coverage_at,
    load_correction,
    raw_bin,
)


@pytest.fixture(scope="module")
def tables():
    return {kind: load_correction(kind) for kind in XP_KINDS}


@pytest.mark.parametrize("kind", XP_KINDS)
def test_table_is_well_formed(tables, kind):
    table = tables[kind]
    assert table.kind == kind
    assert np.all(np.diff(table.breaks) > 0), "inverse breakpoints must increase"
    assert np.all(np.diff(table.raw_edges) > 0), "forward bin edges must increase"
    assert table.corr.shape == (table.raw_edges.size - 1, table.n_coeff)
    assert table.applied.shape == (table.breaks.size - 1, table.n_coeff)
    assert table.coverage.shape == (table.n_interval,)
    assert set(np.unique(table.coverage)) <= {0, 1, 2}


@pytest.mark.parametrize("kind", XP_KINDS)
def test_inverse_has_more_intervals_than_forward_bins(tables, kind):
    """The whole point: overlaps and gaps become intervals of their own."""
    table = tables[kind]
    summary = table.summary()
    assert summary["n_interval"] > summary["n_bin"]
    assert summary["n_interval"] == summary["n_bin"] + summary["n_overlap"] + summary["n_gap"]
    assert summary["n_overlap"] > 0 and summary["n_gap"] > 0


@pytest.mark.parametrize("kind", XP_KINDS)
def test_each_forward_bin_recovers_its_own_correction(tables, kind):
    """Where the interval is covered by one bin, the inverse must be exact."""
    table = tables[kind]
    checked = 0
    for k in range(table.corr.shape[0]):
        raw = np.linspace(table.raw_edges[k], table.raw_edges[k + 1], 9)[1:-1]
        coefficients = np.zeros((raw.size, table.n_coeff))
        coefficients[:, 0] = raw
        published = correct(table, coefficients, np.full(raw.size, k))

        recovered, index = anti_correct(table, published)
        for j in range(raw.size):
            if table.coverage[index[j]] != 1:
                continue
            np.testing.assert_allclose(recovered[j, 0], raw[j], rtol=0, atol=1e-9)
            checked += 1
    assert checked > 0


@pytest.mark.parametrize("kind", XP_KINDS)
def test_transition_intervals_apply_the_midpoint(tables, kind):
    """Overlaps and gaps get the mean of the two neighbouring corrections."""
    table = tables[kind]
    d = table.corr[:, 0]
    high = table.raw_edges[1:] + d
    for index in np.flatnonzero(table.coverage != 1):
        centre = 0.5 * (table.breaks[index] + table.breaks[index + 1])
        covering = [
            k for k in range(table.corr.shape[0])
            if table.raw_edges[k] + d[k] <= centre <= table.raw_edges[k + 1] + d[k]
        ]
        if covering:
            expected = float(np.mean(d[covering]))
        else:
            below = int(np.searchsorted(high, centre, side="left") - 1)
            below = min(max(below, 0), table.corr.shape[0] - 2)
            expected = 0.5 * (d[below] + d[below + 1])
        assert abs(table.applied[index, 0] - expected) < 1e-9


@pytest.mark.parametrize("kind", XP_KINDS)
def test_round_trip_outside_transition_intervals(tables, kind):
    """anti_correct then correct returns the published vector exactly."""
    table = tables[kind]
    rng = np.random.default_rng(11)
    raw = np.zeros((500, table.n_coeff))
    raw[:, 0] = rng.uniform(table.raw_edges[0], table.raw_edges[-1], raw.shape[0])
    raw[:, 1:] = rng.normal(0.0, 0.1, (raw.shape[0], table.n_coeff - 1))
    bins = raw_bin(table, raw[:, 0])
    published = correct(table, raw, bins)

    recovered, interval = anti_correct(table, published)
    ordinary = table.coverage[interval] == 1
    assert ordinary.sum() > 400
    np.testing.assert_allclose(recovered[ordinary], raw[ordinary], rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        correct(table, recovered, bins)[ordinary], published[ordinary], rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("kind", XP_KINDS)
def test_interval_index_is_rejected_by_correct(tables, kind):
    """Guarding against the easy mistake of mixing the two index spaces."""
    table = tables[kind]
    raw = np.zeros((2, table.n_coeff))
    with pytest.raises(ValueError):
        correct(table, raw, np.full(2, table.n_interval - 1))


@pytest.mark.parametrize("kind", XP_KINDS)
def test_values_outside_the_table_clip_to_the_end_intervals(tables, kind):
    table = tables[kind]
    far_below = np.full((3, table.n_coeff), 0.0)
    far_below[:, 0] = table.breaks[0] - 1.0e6
    far_above = np.full((3, table.n_coeff), 0.0)
    far_above[:, 0] = table.breaks[-1] + 1.0e6

    assert np.all(bin_index(table, far_below[:, 0]) == 0)
    assert np.all(bin_index(table, far_above[:, 0]) == table.n_interval - 1)


@pytest.mark.parametrize("kind", XP_KINDS)
def test_non_finite_first_coefficient_raises(tables, kind):
    table = tables[kind]
    for bad in (np.nan, np.inf, -np.inf):
        coefficients = np.zeros((1, table.n_coeff))
        coefficients[0, 0] = bad
        with pytest.raises(ValueError):
            anti_correct(table, coefficients)


@pytest.mark.parametrize("kind", XP_KINDS)
def test_matches_gaiaxpy_bin_selection_on_the_raw_axis(tables, kind):
    """Our extracted edges must select the same bin GaiaXPy would."""
    from gaiaxpy.input_reader import input_correction as ic

    prepared = ic.prepare_corrections(ic.read_correction_file())
    table = tables[kind]
    grid = np.linspace(table.raw_edges[0], table.raw_edges[-1], 2001)
    ours = raw_bin(table, grid)
    theirs = np.array([
        ic._get_correction_index(np.array([value, 0.0, 0.0]), prepared[kind], kind)
        for value in grid
    ])
    np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("kind", XP_KINDS)
def test_batch_and_single_agree(tables, kind):
    table = tables[kind]
    rng = np.random.default_rng(5)
    batch = np.zeros((40, table.n_coeff))
    batch[:, 0] = rng.uniform(table.breaks[0], table.breaks[-1], 40)
    raw_batch, index_batch = anti_correct(table, batch)
    for row in range(batch.shape[0]):
        raw_one, index_one = anti_correct(table, batch[row])
        assert index_one == index_batch[row]
        np.testing.assert_allclose(raw_one, raw_batch[row], rtol=0, atol=0)


@pytest.mark.parametrize("kind", XP_KINDS)
def test_coverage_helper_agrees_with_the_index(tables, kind):
    table = tables[kind]
    values = 0.5 * (table.breaks[:-1] + table.breaks[1:])
    np.testing.assert_array_equal(
        coverage_at(table, values), table.coverage[bin_index(table, values)]
    )
