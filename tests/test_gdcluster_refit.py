"""Behaviour tests for phase 3 (GDCluster) refits of single spectra on small synthetic fields.

Each test builds a 3x3 map (radius 1.5 pixels, so the centre has 8 neighbours) and runs
``refit_spectrum_gdcluster`` on the centre pixel.
"""

import numpy as np
import pytest

import gausspyplus.decomposition.gp_plus as gp_plus
from gausspyplus.spatial_fitting.gdcluster import refit_spectrum_gdcluster

from tests.gdcluster_synthetic import RMS, index_of, make_spatial_fitting

CENTRE = (1, 1)
ALL_PIXELS = [(y, x) for y in range(3) for x in range(3)]
LINE = (1.0, 8.0, 50.0)  # amp (10 rms), fwhm, mean


def refit_centre(sp):
    index = index_of(sp, CENTRE)
    return refit_spectrum_gdcluster(sp, index=index, i=index)


@pytest.fixture
def record_lmfit_calls(monkeypatch):
    """Record (params_fit, params_min, params_max) of every least-squares call made by gp_plus."""
    calls = []
    original = gp_plus._perform_least_squares_fit

    def recording(spectrum, params_fit, settings_improve_fit, params_min=None, params_max=None):
        calls.append((list(params_fit), params_min, params_max))
        return original(spectrum, params_fit, settings_improve_fit, params_min=params_min, params_max=params_max)

    monkeypatch.setattr(gp_plus, "_perform_least_squares_fit", recording)
    return calls


def test_bounds_reach_lmfit_in_every_call_including_quality_control_refit(record_lmfit_calls):
    #  Every neighbour has the line plus a weak component at channel 20 that the centre's data lacks. The
    #  neighbours agree on it, so it is added to the centre; its fit falls below snr_fit and the quality
    #  control removes it, which triggers a second least-squares call. Both calls must carry the bounds.
    weak = (0.2, 6.0, 20.0)
    fits = {loc: [LINE, weak] for loc in ALL_PIXELS}
    fits[CENTRE] = [LINE]
    data = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting((3, 3), data_components=data, fit_components=fits)

    index, fit_results, _, attempted = refit_centre(sp)

    assert attempted and fit_results is not None
    assert len(record_lmfit_calls) >= 2, "expected a quality-control refit after the weak component was removed"
    for params_fit, params_min, params_max in record_lmfit_calls:
        assert params_min is not None and params_max is not None
        assert len(params_min) == len(params_max) == len(params_fit)
    #  The final call fits the line alone, inside the neighbours' range of means (all exactly 50 here).
    _, params_min, params_max = record_lmfit_calls[-1]
    assert params_min[2] <= 50.0 <= params_max[2]
    assert fit_results["N_components"] == 1


def test_no_residual_peak_search_adds_unsupported_components(monkeypatch):
    #  The centre's data holds a strong second line at channel 20 that no neighbour has and that is not in
    #  the centre's decomposition. The residual-peak search of phases 1/2 would add it; phase 3 must not.
    def fail(*args, **kwargs):
        raise AssertionError("phase 3 must not run the residual-peak search")

    monkeypatch.setattr("gausspyplus.spatial_fitting.spatial_fitting.check_for_peaks_in_residual", fail)
    data = {loc: [LINE] for loc in ALL_PIXELS}
    data[CENTRE] = [LINE, (1.0, 6.0, 20.0)]
    fits = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting((3, 3), data_components=data, fit_components=fits)

    _, fit_results, _, _ = refit_centre(sp)

    assert fit_results is not None
    assert fit_results["N_components"] == 1
    assert abs(fit_results["means_fit"][0] - 50.0) < 1.0


def test_weak_wide_prior_survives_on_a_weak_broad_component():
    #  Every pixel: the narrow line plus a weak (2.5 rms), broad (FWHM 40 channels) component that the
    #  decomposition missed. With an amplitude cap above snr_fit and a wide FWHM floor the prior can fit it.
    broad = (2.5 * RMS, 40.0, 50.0)
    data = {loc: [LINE, broad] for loc in ALL_PIXELS}
    fits = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting(
        (3, 3),
        data_components=data,
        fit_components=fits,
        gdcluster_insert_weak_wide_prior=True,
        gdcluster_weak_wide_prior_amp_max_factor=1.0,
        gdcluster_weak_wide_prior_fwhm_min_factor=20.0,
    )

    _, fit_results, _, _ = refit_centre(sp)

    assert fit_results is not None
    assert fit_results["N_components"] == 2
    assert max(fit_results["fwhms_fit"]) >= 20.0


def test_weak_wide_prior_is_not_inserted_when_it_could_not_survive(record_lmfit_calls):
    #  Default amplitude factor 0.3: the cap (0.9 rms) is below snr_fit (1.5 rms), so no prior is added.
    data = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting((3, 3), data_components=data, gdcluster_insert_weak_wide_prior=True)

    _, fit_results, _, _ = refit_centre(sp)

    assert fit_results["N_components"] == 1
    assert all(len(params_fit) == 3 for params_fit, _, _ in record_lmfit_calls)


@pytest.mark.parametrize("insert_prior", [False, True])
def test_fully_unsupported_sightline_is_left_unchanged(record_lmfit_calls, insert_prior):
    #  The centre's only component (channel 30) has no neighbour support, and the neighbours' line at
    #  channel 70 is in only 4 of them (edge pixels), below min_comp = 6, so nothing is added. The centre
    #  keeps its previous fit; it is not refit with the weak, wide prior alone.
    far_line = (1.0, 8.0, 70.0)
    data = {loc: [far_line] for loc in [(0, 1), (1, 0), (1, 2), (2, 1)]}
    data[CENTRE] = [(1.0, 8.0, 30.0)]
    sp = make_spatial_fitting(
        (3, 3),
        data_components=data,
        gdcluster_insert_weak_wide_prior=insert_prior,
        gdcluster_weak_wide_prior_amp_max_factor=1.0,
    )

    index, fit_results, _, attempted = refit_centre(sp)

    assert fit_results is None and not attempted
    assert record_lmfit_calls == []


@pytest.mark.parametrize("strict", [False, True])
def test_strict_neighbor_bounds_exclude_the_outlier_value(record_lmfit_calls, strict):
    #  The neighbours' means span [49.5, 50.5]; the centre's fitted mean is 52 (still matched to them). By
    #  default the mean bound is widened to include 52; with strict bounds it is the neighbours' range and the
    #  start value is clipped into it.
    fits = {loc: [(1.0, 8.0, 49.5 + (k % 2))] for k, loc in enumerate(ALL_PIXELS)}
    fits[CENTRE] = [(1.0, 8.0, 52.0)]
    data = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting(
        (3, 3), data_components=data, fit_components=fits, gdcluster_strict_neighbor_bounds=strict
    )

    refit_centre(sp)

    params_fit, params_min, params_max = record_lmfit_calls[0]
    mean_ini, mean_min, mean_max = params_fit[2], params_min[2], params_max[2]
    if strict:
        assert (mean_min, mean_max) == (49.5, 50.5)
        assert mean_ini == 50.5
    else:
        assert (mean_min, mean_max) == (49.5, 52.0)
        assert mean_ini == 52.0


def test_isolated_component_is_removed():
    #  The centre's fit has the line plus a component at channel 20 that no neighbour has (an isolated noise
    #  feature); step 3 removes it and the refit keeps only the line.
    data = {loc: [LINE] for loc in ALL_PIXELS}
    fits = {loc: [LINE] for loc in ALL_PIXELS}
    fits[CENTRE] = [LINE, (0.5, 6.0, 20.0)]
    sp = make_spatial_fitting((3, 3), data_components=data, fit_components=fits)

    _, fit_results, _, _ = refit_centre(sp)

    assert fit_results["N_components"] == 1
    assert abs(fit_results["means_fit"][0] - 50.0) < 1.0


def test_consensus_component_is_added():
    #  Every pixel's data has a second line at channel 20; every neighbour's fit has it, the centre's fit missed
    #  it. All 8 neighbours support it (> min_comp = 6), so step 4 adds it to the centre.
    second = (0.8, 6.0, 20.0)
    data = {loc: [LINE, second] for loc in ALL_PIXELS}
    fits = {loc: [LINE, second] for loc in ALL_PIXELS}
    fits[CENTRE] = [LINE]
    sp = make_spatial_fitting((3, 3), data_components=data, fit_components=fits)

    _, fit_results, _, _ = refit_centre(sp)

    assert fit_results["N_components"] == 2
    assert min(abs(np.array(fit_results["means_fit"]) - 20.0)) < 1.0


@pytest.mark.parametrize("min_comp, expect_refit", [(6, False), (3, True)])
def test_corner_sightline_support_depends_on_min_comp(min_comp, expect_refit):
    #  A corner pixel has 3 neighbours within 1.5 pixels. With the absolute min_comp = 6 none of its
    #  components can be supported and it keeps its previous fit (review S2, #13); with min_comp = 3 it is refit.
    data = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting((3, 3), data_components=data, gdcluster_min_comp=min_comp)
    index = index_of(sp, (0, 0))

    _, fit_results, neighbors, attempted = refit_spectrum_gdcluster(sp, index=index, i=index)

    assert len(neighbors) == 3
    assert attempted is expect_refit
    assert (fit_results is not None) is expect_refit


def test_nan_neighbours_are_excluded_from_support():
    #  Three of the centre's 8 neighbours are masked (N_components = None): 5 remain, fewer than min_comp = 6,
    #  so the centre's line lacks support and the previous fit is kept (review S2, #13).
    data = {loc: [LINE] for loc in ALL_PIXELS}
    fits = {loc: [LINE] for loc in ALL_PIXELS}
    for loc in [(0, 0), (0, 1), (0, 2)]:
        fits[loc] = None
    sp = make_spatial_fitting((3, 3), data_components=data, fit_components=fits)

    _, fit_results, neighbors, attempted = refit_centre(sp)

    assert sorted(neighbors.tolist()) == [3, 5, 6, 7, 8]
    assert fit_results is None and not attempted


def test_failed_refit_keeps_previous_fit(monkeypatch):
    #  If the least-squares refit returns nothing, the spectrum is reported as attempted but left unchanged.
    data = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting((3, 3), data_components=data)
    monkeypatch.setattr(sp, "_gaussian_fitting", lambda **kwargs: None)

    _, fit_results, _, attempted = refit_centre(sp)

    assert attempted and fit_results is None


def test_empty_neighbours_are_available_but_give_no_support():
    #  Two of the centre's neighbours have no emission (0 components). They count as available neighbours
    #  (8 in total), unlike masked ones, but do not support the centre's line (#13, S4).
    data = {loc: [LINE] for loc in ALL_PIXELS}
    fits = {loc: [LINE] for loc in ALL_PIXELS}
    fits[(0, 0)] = []
    fits[(0, 1)] = []
    sp = make_spatial_fitting((3, 3), data_components=data, fit_components=fits)

    _, fit_results, neighbors, attempted = refit_centre(sp)

    assert len(neighbors) == 8
    assert attempted and fit_results["N_components"] == 1  # still 6 supporting neighbours


@pytest.mark.parametrize("fraction, expect_refit", [(None, False), (0.5, True)])
def test_min_comp_fraction_relaxes_support_at_corners(fraction, expect_refit):
    #  A corner pixel has 3 neighbours: with the absolute min_comp = 6 its line is unsupported; with
    #  gdcluster_min_comp_fraction = 0.5 the threshold is ceil(0.5 * 3) = 2 and the line is kept (#13, S2).
    data = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting((3, 3), data_components=data, gdcluster_min_comp_fraction=fraction)
    index = index_of(sp, (0, 0))

    _, fit_results, _, attempted = refit_spectrum_gdcluster(sp, index=index, i=index)

    assert attempted is expect_refit
    assert (fit_results is not None) is expect_refit


def test_nan_mean_error_does_not_remove_the_component():
    #  A NaN lmfit error on the centre's line used to make every similarity zero, so the line was removed as
    #  unsupported. It is now treated as missing and the fallback is used (#15, C1).
    data = {loc: [LINE] for loc in ALL_PIXELS}
    sp = make_spatial_fitting((3, 3), data_components=data)
    sp.decomposition["means_fit_err"][index_of(sp, CENTRE)] = [float("nan")]

    _, fit_results, _, attempted = refit_centre(sp)

    assert attempted and fit_results["N_components"] == 1
