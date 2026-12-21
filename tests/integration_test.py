"""Golden values of the pipeline on the 10x10 GRS test field (stages: see the fixtures in conftest.py)."""

import pickle

import numpy as np


def is_not_none(x):
    return x is not None


def assert_stats_match(expected_values, actual_values, rtol=2e-2):
    """Integer statistics (e.g. component counts) must match exactly; float statistics (sums of fitted
    parameters) are allowed to drift slightly with the installed numpy/scipy/lmfit versions."""
    assert len(expected_values) == len(actual_values)
    for expected, actual in zip(expected_values, actual_values):
        if isinstance(expected, int):
            assert expected == actual, f"{expected=} != {actual=}"
        else:
            assert np.isclose(expected, actual, rtol=rtol), f"{expected=} not within rtol={rtol} of {actual=}"


def test_prepare_cube(grs_10x10):
    with open(grs_10x10.prepared, "rb") as pfile:
        data_prepared = pickle.load(pfile)
    expected_values = [
        0.10315973929242594,
        10.212814189950166,
    ]
    actual_values = [
        grs_10x10.average_rms,
        sum(rms[0] for rms in data_prepared["error"] if rms[0] is not None),
    ]
    assert_stats_match(expected_values, actual_values)


def test_decompose_cube_gausspy(grs_10x10):
    with open(grs_10x10.decomposed_g, "rb") as pfile:
        data_decomposed = pickle.load(pfile)

    expected_values = [
        181,
        2821.8647475612247,
        302.183306677499,
    ]
    actual_values = [
        sum(filter(is_not_none, data_decomposed["N_components"])),
        sum(map(sum, filter(is_not_none, data_decomposed["fwhms_fit"]))),
        sum(map(sum, filter(is_not_none, data_decomposed["fwhms_fit_err"]))),
    ]
    assert_stats_match(expected_values, actual_values)

    with open(grs_10x10.decomposed, "rb") as pfile:
        data_decomposed_gplus = pickle.load(pfile)
    expected_values = [
        272,
        4210.279681986788,
        572.5082893844038,
        14.174536904795435,
        117.25885765551081,
        -46522.959923033035,
        107,
        70,
    ]
    actual_values = [
        sum(filter(is_not_none, data_decomposed_gplus["N_components"])),
        sum(map(sum, filter(is_not_none, data_decomposed_gplus["fwhms_fit"]))),
        sum(map(sum, filter(is_not_none, data_decomposed_gplus["fwhms_fit_err"]))),
        sum(filter(is_not_none, data_decomposed_gplus["pvalue"])),
        sum(filter(is_not_none, data_decomposed_gplus["best_fit_rchi2"])),
        sum(filter(is_not_none, data_decomposed_gplus["best_fit_aicc"])),
        sum(map(sum, filter(is_not_none, data_decomposed_gplus["log_gplus"]))),
        sum(len(x) for x in data_decomposed_gplus["log_gplus"] if x is not None and bool(x)),
    ]
    assert_stats_match(expected_values, actual_values)


def test_spatial_fitting_phase_1(grs_10x10):
    with open(grs_10x10.phase_1, "rb") as pfile:
        data_spatial_fitted_phase_1 = pickle.load(pfile)

    #  Golden values regenerated 2026-07 on numpy 2.2/scipy 1.15/lmfit 1.3; the iterative refit loop amplifies
    #  solver drift, so results differ from the original numpy 1.22/scipy 1.9 stack
    #  (was [2, 268, 4122.733, 540.444, 29]). Component counts and refitting_iteration are stable across
    #  platforms; the fit-error sums and per-spectrum refit_iteration counts flip slightly between BLAS
    #  implementations (e.g. macOS Accelerate vs Linux OpenBLAS) and get wider tolerances.
    #  Regenerated 2026-12 (#9): quality-control refits now keep the neighbour bounds, which moves 5 of 100
    #  spectra (was 4155.947, 552.67, 27 before that fix).
    assert grs_10x10.refitting_iteration_phase_1 == 2
    assert sum(filter(is_not_none, data_spatial_fitted_phase_1["N_components"])) == 267
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_1["fwhms_fit"]))), 4133.950, rtol=2e-2
    )
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_1["fwhms_fit_err"]))), 548.72, rtol=5e-2
    )
    assert abs(sum(data_spatial_fitted_phase_1["refit_iteration"]) - 26) <= 2


def test_spatial_fitting_phase_2(grs_10x10):
    with open(grs_10x10.phase_2, "rb") as pfile:
        data_spatial_fitted_phase_2 = pickle.load(pfile)

    #  Golden values regenerated 2026-07 on numpy 2.2/scipy 1.15/lmfit 1.3 (was [7, 268, 4130.290, 542.379, 1]).
    #  Regenerated 2026-12 (#9): quality-control refits now keep the neighbour bounds, which moves 6 of 100
    #  spectra (was [6, 267, 4155.947, 552.67, 0] before that fix). Since then the number of phase 2 iterations
    #  also differs between platforms: 8 on macOS/Accelerate, 7 on Linux/OpenBLAS (CI).
    assert abs(grs_10x10.refitting_iteration_phase_2 - 8) <= 1
    assert sum(filter(is_not_none, data_spatial_fitted_phase_2["N_components"])) == 267
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_2["fwhms_fit"]))), 4127.480, rtol=2e-2
    )
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_2["fwhms_fit_err"]))), 550.41, rtol=5e-2
    )
    assert abs(sum(data_spatial_fitted_phase_2["refit_iteration"]) - 2) <= 2
