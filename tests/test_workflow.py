"""pytest tests for module prepare.py"""
import os
import pickle
from pathlib import Path

from astropy.io import fits

import numpy as np
import pytest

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
    assert np.isclose(sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_1["fwhms_fit"]))), 1064.33, rtol=2e-2)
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
    assert np.isclose(sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_2["fwhms_fit"]))), 1064.33, rtol=2e-2)
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_2["fwhms_fit_err"]))), 145.24, rtol=5e-2
    )
    assert sum(data_spatial_fitted_phase_2["refit_iteration"]) == 0


GOLDEN_PHASE_3_N_COMPONENTS = 50
GOLDEN_PHASE_3_SUM_FWHM = 827.51
GOLDEN_PHASE_3_SUM_AMP = 20.797


def test_gdcluster_phase3_never_worsens_negative_residuals(grs_5x5_phase_2):
    """Phase 3 (gdcluster) must never accept a refit that introduces/worsens negative residuals.

    Runs phase 3 on the phase-2 output of the 5x5 GRS test field (mirroring how the notebook
    chains it; built from scratch by the 'grs_5x5_phase_2' fixture) and, for every spectrum phase 3
    actually refit, asserts 'N_neg_res_peak' did not increase relative to its phase-2 value. This
    also exercises the degenerate-bounds fix ('Parameter 'pN' has min == max', observed on real
    data) end-to-end: the run must complete without any "Error during gdcluster refit" spectra.
    It also checks phase 3's output statistics against golden values.
    """
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    with open(grs_5x5_phase_2["phase_2"], "rb") as pfile:
        before = pickle.load(pfile)

    sp = SpatialFitting()
    sp.path_to_pickle_file = grs_5x5_phase_2["prepared"]
    sp.path_to_decomp_file = grs_5x5_phase_2["phase_2"]
    sp.use_ncpus = 1
    sp.log_output = False
    sp.verbose = False
    sp.refit_gdcluster = True
    sp.gdcluster_neighbor_radius = 2.5
    sp.spatial_fitting_gdcluster()

    with open(Path(sp.decomp_dirname) / f"{sp.fin_filename}.pickle", "rb") as pfile:
        after = pickle.load(pfile)

    #  Phase 3 golden values (macOS, 2026-12, after #13; radius 2.5, other settings at their defaults; after #9/#12
    #  they were 51, 854.68, 20.991). Platform drift: Linux/OpenBLAS (CI) gives 49 components, macOS/Accelerate 50. The support threshold
    #  (min_comp) turns small solver differences into a flipped component, so the count gets +-1 and the sums
    #  rtol 5e-2 (one component is about 2 % of the FWHM sum).
    n_components = sum(filter(is_not_none, after["N_components"]))
    assert abs(n_components - GOLDEN_PHASE_3_N_COMPONENTS) <= 1, n_components
    assert np.isclose(sum(map(sum, filter(is_not_none, after["fwhms_fit"]))), GOLDEN_PHASE_3_SUM_FWHM, rtol=5e-2)
    assert np.isclose(sum(map(sum, filter(is_not_none, after["amplitudes_fit"]))), GOLDEN_PHASE_3_SUM_AMP, rtol=5e-2)

    #  Phase 3 resets 'refit_iteration' but keeps the phase 1/2 counts (#15, C3).
    assert after["refit_iteration_pre_p3"] == before["refit_iteration"]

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
        assert (
            sp.fin_filename == "grs-test_field_5x5_g+_fit_fin_sf-p3"
        ), f"unexpected fin_filename {sp.fin_filename!r} for input suffix {input_suffix!r}"


def test_gdcluster_flag_off_no_side_effects(grs_5x5_phase_2):
    """Phase 3 (gdcluster) settings must not change phase 1's behaviour at all.

    Runs phase 1 twice on the same input on this machine: once with every phase 3 setting at its default and
    once with every phase 3 setting changed. The two decomposition dicts must be *equal* (not merely close).
    Both runs share the platform, so this holds on any BLAS (an earlier version compared with a golden pickle
    made on macOS and failed on Linux CI). The comparison with phase 1 before phase 3 existed was done once,
    for PR #3; since #9 keeps fit bounds in quality-control refits, phase 1 itself differs from that version.
    """
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    phase_3_settings_changed = {
        "refit_gdcluster": True,
        "gdcluster_r_vdiff": 2.0,
        "gdcluster_min_comp": 2,
        "gdcluster_min_comp_fraction": 0.5,
        "gdcluster_neighbor_radius": 3.5,
        "gdcluster_strict_neighbor_bounds": True,
        "gdcluster_mean_error_fallback": 3.0,
        "gdcluster_mean_error_cap": 2.0,
        "gdcluster_max_iterations": 3,
        "gdcluster_insert_weak_wide_prior": True,
        "gdcluster_weak_wide_prior_amp_max_factor": 0.9,
        "gdcluster_weak_wide_prior_fwhm_min_factor": 10.0,
    }

    def run_phase_1(fin_filename, settings):
        sp = SpatialFitting()
        sp.path_to_pickle_file = grs_5x5_phase_2["prepared"]
        sp.path_to_decomp_file = grs_5x5_phase_2["decomposed"]
        sp.fin_filename = fin_filename
        sp.refit_blended = True
        sp.refit_neg_res_peak = True
        sp.refit_broad = True
        sp.refit_residual = True
        sp.refit_ncomps = True
        sp.use_ncpus = 1
        sp.log_output = False
        sp.verbose = False
        for key, value in settings.items():
            assert hasattr(sp, key), key
            setattr(sp, key, value)
        sp.spatial_fitting()
        with open(Path(sp.decomp_dirname) / f"{fin_filename}.pickle", "rb") as pfile:
            return pickle.load(pfile)

    from dataclasses import fields
    from gausspyplus.definitions.definitions import SettingsGDCluster

    #  A new phase 3 setting must be added above, so this test covers it.
    assert set(phase_3_settings_changed) == {f.name for f in fields(SettingsGDCluster)}
    assert SpatialFitting().refit_gdcluster is False  # the opt-in flag must default to off
    data_default = run_phase_1("grs-test_field_5x5_g+_fit_fin_sf-p1_gdcluster_default", {})
    data_changed = run_phase_1("grs-test_field_5x5_g+_fit_fin_sf-p1_gdcluster_changed", phase_3_settings_changed)

    assert data_default == data_changed


if __name__ == "__main__":
    # test_prepare_cube()
    test_decompose_cube_gausspy()
    # test_spatial_fitting_phase_1()
    # test_spatial_fitting_phase_2()
    # test_gdcluster_flag_off_no_side_effects()


@pytest.mark.parametrize("refit_gdcluster", [False, True])
def test_refit_gdcluster_switch_runs_phase_3_after_phase_2(grs_5x5_phase_2, tmp_path, refit_gdcluster):
    """With 'refit_gdcluster = True' phase 2 runs phase 3 on its own output (#12, maintainer decision 2026-12-06);
    with the default False it does not. The automatic run must equal an explicit 'spatial_fitting_gdcluster()'
    call on the phase 2 output."""
    import shutil
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    (tmp_path / "gpy_decomposed").mkdir()
    phase_1 = tmp_path / "gpy_decomposed" / grs_5x5_phase_2["phase_1"].name
    shutil.copy(grs_5x5_phase_2["phase_1"], phase_1)

    sp = SpatialFitting()
    sp.path_to_pickle_file = grs_5x5_phase_2["prepared"]
    sp.path_to_decomp_file = phase_1
    sp.refit_blended = sp.refit_neg_res_peak = sp.refit_broad = sp.refit_residual = False
    sp.refit_ncomps = True
    sp.use_ncpus, sp.log_output, sp.verbose = 1, False, False
    sp.refit_gdcluster = refit_gdcluster
    sp.gdcluster_neighbor_radius = 2.5
    sp.spatial_fitting(continuity=True)

    path_phase_2 = tmp_path / "gpy_decomposed" / "grs-test_field_5x5_g+_fit_fin_sf-p2.pickle"
    path_phase_3 = tmp_path / "gpy_decomposed" / "grs-test_field_5x5_g+_fit_fin_sf-p3.pickle"
    assert path_phase_2.exists()
    assert path_phase_3.exists() is refit_gdcluster
    if not refit_gdcluster:
        return

    with open(path_phase_3, "rb") as pfile:
        automatic = pickle.load(pfile)
    explicit_run = SpatialFitting()
    explicit_run.path_to_pickle_file = grs_5x5_phase_2["prepared"]
    explicit_run.path_to_decomp_file = path_phase_2
    explicit_run.fin_filename = "explicit_sf-p3"
    explicit_run.use_ncpus, explicit_run.log_output, explicit_run.verbose = 1, False, False
    explicit_run.refit_gdcluster = True
    explicit_run.gdcluster_neighbor_radius = 2.5
    explicit_run.spatial_fitting_gdcluster()
    with open(tmp_path / "gpy_decomposed" / "explicit_sf-p3.pickle", "rb") as pfile:
        explicit = pickle.load(pfile)
    for key in ["N_components", "amplitudes_fit", "fwhms_fit", "means_fit"]:
        assert automatic[key] == explicit[key], key
