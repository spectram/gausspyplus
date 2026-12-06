"""pytest tests for module prepare.py"""
import os
import pickle
from pathlib import Path

from astropy.io import fits

import numpy as np

ROOT = Path(os.path.realpath(__file__)).parents[1]
DATA = fits.getdata(ROOT / "data" / "grs-test_field_5x5.fits")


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


def _remove_old_files():
    for dirname in ["gpy_prepared", "gpy_decomposed"]:
        if (path_files := ROOT / "tests" / "test_grs" / dirname).exists():
            for file in [
                filepath
                for filepath in path_files.iterdir()
                if filepath.is_file() and filepath.stem.startswith("grs-test_field_5x5")
            ]:
                file.unlink()


def test_prepare_cube():
    from gausspyplus.preparation.prepare import GaussPyPrepare

    _remove_old_files()

    prepare = GaussPyPrepare()
    prepare.path_to_file = ROOT / "data" / "grs-test_field_5x5.fits"
    prepare.dirpath_gpy = ROOT / "tests" / "test_grs"
    prepare.use_ncpus = 1
    prepare.log_output = False
    prepare.verbose = False
    prepare.prepare_cube()
    with open(ROOT / "tests" / "test_grs/gpy_prepared/grs-test_field_5x5.pickle", "rb") as pfile:
        data_prepared = pickle.load(pfile)
    expected_values = [
        0.10368931207074261,
        2.5922328017685654,
    ]
    actual_values = [
        prepare.average_rms,
        np.array(data_prepared["error"]).sum(),
    ]
    assert_stats_match(expected_values, actual_values)


def test_decompose_cube_gausspy():
    from gausspyplus.decomposition.decompose import GaussPyDecompose

    decompose = GaussPyDecompose()
    decompose.path_to_pickle_file = ROOT / "tests" / "test_grs/gpy_prepared/grs-test_field_5x5.pickle"
    decompose.alpha1 = 2.58
    decompose.alpha2 = 5.14
    decompose.suffix = "_g"
    decompose.use_ncpus = 1
    decompose.log_output = False
    decompose.verbose = False
    decompose.improve_fitting = False
    decompose.decompose()
    with open(
        ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g_fit_fin.pickle",
        "rb",
    ) as pfile:
        data_decomposed = pickle.load(pfile)

    expected_values = [
        40,
        698.5091534299819,
        86.91178374709153,
    ]
    actual_values = [
        np.array(data_decomposed["N_components"]).sum(),
        sum(map(sum, filter(is_not_none, data_decomposed["fwhms_fit"]))),
        sum(map(sum, filter(is_not_none, data_decomposed["fwhms_fit_err"]))),
    ]
    assert_stats_match(expected_values, actual_values)

    decompose.improve_fitting = True
    decompose.suffix = "_g+"
    decompose.decompose()
    with open(
        ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g+_fit_fin.pickle",
        "rb",
    ) as pfile:
        data_decomposed_gplus = pickle.load(pfile)
    expected_values = [
        63,
        1078.5970429518438,
        147.2004731702768,
        4.3322788117455175,
        30.872647664381116,
        -12029.69958608633,
        24,
        25,
    ]
    actual_values = [
        np.array(data_decomposed_gplus["N_components"]).sum(),
        sum(map(sum, filter(is_not_none, data_decomposed_gplus["fwhms_fit"]))),
        sum(map(sum, filter(is_not_none, data_decomposed_gplus["fwhms_fit_err"]))),
        sum(data_decomposed_gplus["pvalue"]),
        sum(data_decomposed_gplus["best_fit_rchi2"]),
        sum(data_decomposed_gplus["best_fit_aicc"]),
        sum(map(sum, filter(is_not_none, data_decomposed_gplus["log_gplus"]))),
        len(data_decomposed_gplus["log_gplus"]),
    ]
    assert_stats_match(expected_values, actual_values)

    # TODO: test a new decomposition round with n_max_comps


def test_spatial_fitting_phase_1():
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    sp = SpatialFitting()
    sp.path_to_pickle_file = ROOT / "tests" / "test_grs/gpy_prepared/grs-test_field_5x5.pickle"
    #  Filepath to the pickled dictionary of the decomposition results
    sp.path_to_decomp_file = ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g+_fit_fin.pickle"
    sp.refit_blended = True
    sp.refit_neg_res_peak = True
    sp.refit_broad = True
    sp.flag_residual = True
    sp.refit_residual = True
    sp.refit_ncomps = True
    sp.use_ncpus = 1
    sp.log_output = True
    sp.verbose = True
    sp.spatial_fitting()

    with open(
        ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g+_fit_fin_sf-p1.pickle",
        "rb",
    ) as pfile:
        data_spatial_fitted_phase_1 = pickle.load(pfile)

    # TODO: The spatial refitting seems to refit the spectra, because the values are slightly changed; this makes no
    #  difference to the results but might prolong the whole spatial refitting unnecessarily, because refit_iteration
    #  is still increased -> it's better in such cases to compare whether the number of components or fit values have
    #  changed substantially with np.allclose -> if not, the values from the previous iteration should be kept
    # TODO: check whether refit_iteration tracks the number of how often a spectrum has been refit
    #  Golden values regenerated 2026-07 on numpy 2.2/scipy 1.15/lmfit 1.3; the iterative refit loop amplifies
    #  solver drift, so results differ from the original numpy 1.22/scipy 1.9 stack (was [1078.570, 135.076, 8]).
    #  The fit-error sums and per-spectrum refit_iteration counts flip slightly between BLAS implementations
    #  (e.g. macOS Accelerate vs Linux OpenBLAS) and get wider tolerances.
    #  Regenerated 2026-12 (#9): quality-control refits now keep the neighbour bounds, which moves 3 of 25
    #  spectra (was 1078.92, 147.27 before that fix).
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_1["fwhms_fit"]))), 1064.33, rtol=2e-2
    )
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_1["fwhms_fit_err"]))), 145.24, rtol=5e-2
    )
    assert abs(sum(data_spatial_fitted_phase_1["refit_iteration"]) - 7) <= 2


def test_spatial_fitting_phase_2():
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    sp = SpatialFitting()
    sp.path_to_pickle_file = ROOT / "tests" / "test_grs/gpy_prepared/grs-test_field_5x5.pickle"
    #  Filepath to the pickled dictionary of the decomposition results
    sp.path_to_decomp_file = ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g+_fit_fin_sf-p1.pickle"
    sp.refit_blended = False
    sp.refit_neg_res_peak = False
    sp.refit_broad = False
    sp.refit_residual = False
    sp.refit_ncomps = True
    sp.use_ncpus = 1
    sp.log_output = True
    sp.verbose = True
    sp.spatial_fitting(continuity=True)

    with open(
        ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g+_fit_fin_sf-p2.pickle",
        "rb",
    ) as pfile:
        data_spatial_fitted_phase_2 = pickle.load(pfile)

    #  Golden values regenerated 2026-07 on numpy 2.2/scipy 1.15/lmfit 1.3 (was [1078.570, 135.076, 0]).
    #  Regenerated 2026-12 (#9): quality-control refits now keep the neighbour bounds, which moves 3 of 25
    #  spectra (was 1078.92, 147.27 before that fix).
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_2["fwhms_fit"]))), 1064.33, rtol=2e-2
    )
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_2["fwhms_fit_err"]))), 145.24, rtol=5e-2
    )
    assert sum(data_spatial_fitted_phase_2["refit_iteration"]) == 0


def test_gdcluster_phase3_never_worsens_negative_residuals():
    """Phase 3 (gdcluster) must never accept a refit that introduces/worsens negative residuals.

    Runs phase 3 on the phase-2 output of the 5x5 GRS test field (mirroring how the notebook
    chains it) and, for every spectrum phase 3 actually refit, asserts 'N_neg_res_peak' did not
    increase relative to its phase-2 value. This also exercises the degenerate-bounds fix
    ('Parameter 'pN' has min == max', observed on real data) end-to-end: the run must complete
    without any "Error during gdcluster refit" spectra.
    """
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    with open(
        ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g+_fit_fin_sf-p2.pickle",
        "rb",
    ) as pfile:
        before = pickle.load(pfile)

    sp = SpatialFitting()
    sp.path_to_pickle_file = ROOT / "tests" / "test_grs/gpy_prepared/grs-test_field_5x5.pickle"
    sp.path_to_decomp_file = ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g+_fit_fin_sf-p2.pickle"
    sp.fin_filename = "grs-test_field_5x5_g+_fit_fin_sf-p2_sf-p3_test"
    sp.use_ncpus = 1
    sp.log_output = False
    sp.verbose = False
    sp.refit_gdcluster = True
    sp.gdcluster_neighbor_radius = 2.5
    sp.spatial_fitting_gdcluster()

    with open(
        ROOT / "tests" / "test_grs/gpy_decomposed" / f"{sp.fin_filename}.pickle",
        "rb",
    ) as pfile:
        after = pickle.load(pfile)

    n_checked = 0
    for idx, refit_iteration in enumerate(after["refit_iteration"]):
        if not refit_iteration:
            continue  # phase 3 left this spectrum unchanged
        n_neg_res_before = before["N_neg_res_peak"][idx] or 0
        n_neg_res_after = after["N_neg_res_peak"][idx] or 0
        assert (
            n_neg_res_after <= n_neg_res_before
        ), f"phase 3 worsened negative residuals for spectrum {idx}: {n_neg_res_before} -> {n_neg_res_after}"
        n_checked += 1

    assert n_checked > 0  # sanity check that phase 3 actually refit something on this field


def test_gdcluster_fin_filename_matches_phase_1_2_convention():
    """Phase 3's auto-derived output filename must follow the same convention as phases 1/2:
    '<decompose stem>_sf-pN', not '<decompose stem>_sf-p1_sf-p3' / '..._sf-p2_sf-p3'.

    Phases 1/2 strip the prior phase's own suffix before appending theirs (see
    'SpatialFitting._check_settings': phase 2's 'fin_filename' strips '_sf-p1' before adding
    '_sf-p2'); phase 3 must do the same regardless of which phase's output it is chained from.
    """
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    decomp_dir = ROOT / "tests" / "test_grs/gpy_decomposed"

    for input_suffix in ["", "_sf-p1", "_sf-p2"]:
        sp = SpatialFitting()
        sp.path_to_pickle_file = ROOT / "tests" / "test_grs/gpy_prepared/grs-test_field_5x5.pickle"
        sp.path_to_decomp_file = decomp_dir / f"grs-test_field_5x5_g+_fit_fin{input_suffix}.pickle"
        sp.gdcluster_neighbor_radius = 2.5
        sp._check_settings_gdcluster()
        assert sp.fin_filename == "grs-test_field_5x5_g+_fit_fin_sf-p3", (
            f"unexpected fin_filename {sp.fin_filename!r} for input suffix {input_suffix!r}"
        )


def test_gdcluster_flag_off_no_side_effects():
    """Adding the opt-in phase 3 (gdcluster) code must not change phase 1's behaviour at all.

    Reruns phase 1 with 'refit_gdcluster' left at its default (False, untouched) and asserts the
    resulting decomposition dict is *equal* (not merely close) to a golden reference captured
    from 'refactor' HEAD before the gdcluster code was added (same platform, same settings, same
    'use_ncpus=1' -> deterministic). This is the literal "flag OFF -> zero behaviour change"
    regression test for the phase 3 (gdcluster) feature.
    """
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    sp = SpatialFitting()
    sp.path_to_pickle_file = ROOT / "tests" / "test_grs/gpy_prepared/grs-test_field_5x5.pickle"
    sp.path_to_decomp_file = ROOT / "tests" / "test_grs/gpy_decomposed/grs-test_field_5x5_g+_fit_fin.pickle"
    sp.fin_filename = "grs-test_field_5x5_g+_fit_fin_sf-p1_gdcluster_flag_off_check"
    sp.refit_blended = True
    sp.refit_neg_res_peak = True
    sp.refit_broad = True
    sp.refit_residual = True
    sp.refit_ncomps = True
    sp.use_ncpus = 1
    sp.log_output = True
    sp.verbose = True
    assert sp.refit_gdcluster is False  # the opt-in flag must default to off
    sp.spatial_fitting()

    with open(
        ROOT / "tests" / "test_grs/gpy_decomposed" / f"{sp.fin_filename}.pickle",
        "rb",
    ) as pfile:
        data_new = pickle.load(pfile)

    with open(ROOT / "tests" / "golden" / "phase1_pre_gdcluster.pickle", "rb") as pfile:
        data_golden = pickle.load(pfile)

    assert data_new == data_golden


if __name__ == "__main__":
    # test_prepare_cube()
    test_decompose_cube_gausspy()
    # test_spatial_fitting_phase_1()
    # test_spatial_fitting_phase_2()
    # test_gdcluster_flag_off_no_side_effects()
