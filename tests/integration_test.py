import os
import pickle
import shutil
from pathlib import Path

import pytest
from astropy.io import fits

import numpy as np

ROOT = Path(os.path.realpath(__file__)).parents[1]
filepath = Path(ROOT / "data" / "grs-test_field_10x10.fits")
DATA = fits.getdata(filepath)

# TODO: Delete created pickle files after running the tests; otherwise intermediate-stage pickle files can still be
#  used if an intermediate stage fails and later tests seem to pass even though they should not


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
                if filepath.is_file() and filepath.stem.startswith("grs-test_field_10x10")
            ]:
                file.unlink()


# @pytest.mark.skip(reason="Temporarily disabled to make tests run quicker")
def test_prepare_cube():
    from gausspyplus.preparation.prepare import GaussPyPrepare

    _remove_old_files()

    prepare = GaussPyPrepare()
    prepare.path_to_file = str(filepath)
    prepare.dirpath_gpy = str(ROOT / "tests" / "test_grs")
    prepare.use_ncpus = 1
    prepare.log_output = False
    prepare.verbose = False
    prepare.prepare_cube()
    with open(ROOT / "tests" / f"test_grs/gpy_prepared/{filepath.stem}.pickle", "rb") as pfile:
        data_prepared = pickle.load(pfile)

    expected_values = [
        0.10315973929242594,
        10.212814189950166,
    ]
    actual_values = [
        prepare.average_rms,
        sum(rms[0] for rms in data_prepared["error"] if rms[0] is not None),
    ]
    assert_stats_match(expected_values, actual_values)


# @pytest.mark.skip(reason="Temporarily disabled to make tests run quicker")
def test_decompose_cube_gausspy():
    from gausspyplus.decomposition.decompose import GaussPyDecompose

    decompose = GaussPyDecompose()
    decompose.path_to_pickle_file = str(ROOT / "tests" / f"test_grs/gpy_prepared/{filepath.stem}.pickle")
    decompose.alpha1 = 2.58
    decompose.alpha2 = 5.14
    decompose.suffix = "_g"
    decompose.use_ncpus = 1
    decompose.log_output = False
    decompose.verbose = False
    decompose.improve_fitting = False
    decompose.decompose()
    with open(
        ROOT / "tests" / f"test_grs/gpy_decomposed/{filepath.stem}_g_fit_fin.pickle",
        "rb",
    ) as pfile:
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

    decompose.improve_fitting = True
    decompose.suffix = "_g+"
    decompose.decompose()
    with open(
        ROOT / "tests" / f"test_grs/gpy_decomposed/{filepath.stem}_g+_fit_fin.pickle",
        "rb",
    ) as pfile:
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

    # TODO: test a new decomposition round with n_max_comps


# @pytest.mark.skip(reason="Temporarily disabled to make tests run quicker")
def test_spatial_fitting_phase_1():
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    sp = SpatialFitting()
    sp.path_to_pickle_file = str(ROOT / "tests" / f"test_grs/gpy_prepared/{filepath.stem}.pickle")
    #  Filepath to the pickled dictionary of the decomposition results
    sp.path_to_decomp_file = str(ROOT / "tests" / f"test_grs/gpy_decomposed/{filepath.stem}_g+_fit_fin.pickle")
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
        ROOT / "tests" / f"test_grs/gpy_decomposed/{filepath.stem}_g+_fit_fin_sf-p1.pickle",
        "rb",
    ) as pfile:
        data_spatial_fitted_phase_1 = pickle.load(pfile)

    # TODO: The spatial refitting seems to refit the spectra, because the values are slightly changed; this makes no
    #  difference to the results but might prolong the whole spatial refitting unnecessarily, because refit_iteration
    #  is still increased -> it's better in such cases to compare whether the number of components or fit values have
    #  changed substantially with np.allclose -> if not, the values from the previous iteration should be kept
    # TODO: check whether refit_iteration tracks the number of how often a spectrum has been refit
    #  Golden values regenerated 2026-07 on numpy 2.2/scipy 1.15/lmfit 1.3; the iterative refit loop amplifies
    #  solver drift, so results differ from the original numpy 1.22/scipy 1.9 stack
    #  (was [2, 268, 4122.733, 540.444, 29]). Component counts and refitting_iteration are stable across
    #  platforms; the fit-error sums and per-spectrum refit_iteration counts flip slightly between BLAS
    #  implementations (e.g. macOS Accelerate vs Linux OpenBLAS) and get wider tolerances.
    #  Regenerated 2026-12 (#9): quality-control refits now keep the neighbour bounds, which moves 5 of 100
    #  spectra (was 4155.947, 552.67, 27 before that fix).
    assert sp.refitting_iteration == 2
    assert sum(filter(is_not_none, data_spatial_fitted_phase_1["N_components"])) == 267
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_1["fwhms_fit"]))), 4133.950, rtol=2e-2
    )
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_1["fwhms_fit_err"]))), 548.72, rtol=5e-2
    )
    assert abs(sum(data_spatial_fitted_phase_1["refit_iteration"]) - 26) <= 2


# @pytest.mark.skip(reason="Temporarily disabled to make tests run quicker")
def test_spatial_fitting_phase_2():
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    sp = SpatialFitting()
    sp.path_to_pickle_file = str(ROOT / "tests" / f"test_grs/gpy_prepared/{filepath.stem}.pickle")
    #  Filepath to the pickled dictionary of the decomposition results
    sp.path_to_decomp_file = str(ROOT / "tests" / f"test_grs/gpy_decomposed/{filepath.stem}_g+_fit_fin_sf-p1.pickle")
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
        ROOT / "tests" / f"test_grs/gpy_decomposed/{filepath.stem}_g+_fit_fin_sf-p2.pickle",
        "rb",
    ) as pfile:
        data_spatial_fitted_phase_2 = pickle.load(pfile)

    #  Golden values regenerated 2026-07 on numpy 2.2/scipy 1.15/lmfit 1.3 (was [7, 268, 4130.290, 542.379, 1]).
    #  Regenerated 2026-12 (#9): quality-control refits now keep the neighbour bounds, which moves 6 of 100
    #  spectra (was [6, 267, 4155.947, 552.67, 0] before that fix). Since then the number of phase 2 iterations
    #  also differs between platforms: 8 on macOS/Accelerate, 7 on Linux/OpenBLAS (CI).
    assert abs(sp.refitting_iteration - 8) <= 1
    assert sum(filter(is_not_none, data_spatial_fitted_phase_2["N_components"])) == 267
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_2["fwhms_fit"]))), 4127.480, rtol=2e-2
    )
    assert np.isclose(
        sum(map(sum, filter(is_not_none, data_spatial_fitted_phase_2["fwhms_fit_err"]))), 550.41, rtol=5e-2
    )
    assert abs(sum(data_spatial_fitted_phase_2["refit_iteration"]) - 2) <= 2


if __name__ == "__main__":
    test_prepare_cube()
    test_decompose_cube_gausspy()
    test_spatial_fitting_phase_1()
    test_spatial_fitting_phase_2()
