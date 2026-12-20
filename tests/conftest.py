"""Shared fixtures.

The GRS fixtures run the pipeline (prepare -> decompose -> phase 1 -> phase 2 -> phase 3) once per test session in
a fresh temporary directory, so the phase 3 tests do not depend on files left in ``tests/test_grs`` by other tests
(or by an earlier session).
"""

import os
from pathlib import Path

import pytest

ROOT = Path(os.path.realpath(__file__)).parents[1]


@pytest.fixture(scope="session")
def grs_5x5_phase_2(tmp_path_factory):
    """Paths of the 5x5 GRS field's prepared, decomposed (g+), phase 1 and phase 2 pickles, built from scratch."""
    from gausspyplus.decomposition.decompose import GaussPyDecompose
    from gausspyplus.preparation.prepare import GaussPyPrepare
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    dirpath = tmp_path_factory.mktemp("grs_5x5")
    stem = "grs-test_field_5x5"

    prepare = GaussPyPrepare()
    prepare.path_to_file = ROOT / "data" / f"{stem}.fits"
    prepare.dirpath_gpy = dirpath
    prepare.use_ncpus, prepare.log_output, prepare.verbose = 1, False, False
    prepare.prepare_cube()
    prepared = dirpath / "gpy_prepared" / f"{stem}.pickle"

    decompose = GaussPyDecompose()
    decompose.path_to_pickle_file = prepared
    decompose.alpha1, decompose.alpha2 = 2.58, 5.14
    decompose.suffix = "_g+"
    decompose.improve_fitting = True
    decompose.use_ncpus, decompose.log_output, decompose.verbose = 1, False, False
    decompose.decompose()
    decomposed = dirpath / "gpy_decomposed" / f"{stem}_g+_fit_fin.pickle"

    def spatial_fitting(path_to_decomp_file, **settings):
        sp = SpatialFitting()
        sp.path_to_pickle_file = prepared
        sp.path_to_decomp_file = path_to_decomp_file
        sp.use_ncpus, sp.log_output, sp.verbose = 1, False, False
        for key, value in settings.items():
            setattr(sp, key, value)
        return sp

    spatial_fitting(
        decomposed,
        refit_blended=True,
        refit_neg_res_peak=True,
        refit_broad=True,
        flag_residual=True,
        refit_residual=True,
        refit_ncomps=True,
    ).spatial_fitting()
    phase_1 = dirpath / "gpy_decomposed" / f"{stem}_g+_fit_fin_sf-p1.pickle"

    spatial_fitting(
        phase_1,
        refit_blended=False,
        refit_neg_res_peak=False,
        refit_broad=False,
        refit_residual=False,
        refit_ncomps=True,
    ).spatial_fitting(continuity=True)
    phase_2 = dirpath / "gpy_decomposed" / f"{stem}_g+_fit_fin_sf-p2.pickle"

    return {"prepared": prepared, "decomposed": decomposed, "phase_1": phase_1, "phase_2": phase_2}
