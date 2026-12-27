"""Shared fixtures.

The GRS fixtures run the pipeline (prepare -> decompose -> phase 1 -> phase 2) lazily, once per test session, in a
fresh temporary directory. Every test asks for the stage it needs, so no test depends on the order in which tests run
or on files left behind by another test or by an earlier session.
"""

import os
from functools import cached_property
from pathlib import Path

import pytest

ROOT = Path(os.path.realpath(__file__)).parents[1]


class GrsPipeline:
    """The pipeline stages for one GRS test field; each stage is run on first access and builds on the one before."""

    def __init__(self, stem, dirpath, path_type=Path):
        self.stem = stem
        self.dirpath = dirpath
        #  the stages accept paths as 'str' or 'pathlib.Path'; both are exercised
        self.path_type = path_type

    def path_decomposed(self, suffix):
        return self.dirpath / "gpy_decomposed" / f"{self.stem}{suffix}.pickle"

    @cached_property
    def prepared(self):
        from gausspyplus.preparation.prepare import GaussPyPrepare

        prepare = GaussPyPrepare()
        prepare.path_to_file = self.path_type(ROOT / "data" / f"{self.stem}.fits")
        prepare.dirpath_gpy = self.path_type(self.dirpath)
        prepare.use_ncpus, prepare.log_output, prepare.verbose = 1, False, False
        prepare.prepare_cube()
        self.average_rms = prepare.average_rms
        return self.dirpath / "gpy_prepared" / f"{self.stem}.pickle"

    def decompose_settings(self):
        """A decomposition of the prepared field with the settings used for the golden values."""
        from gausspyplus.decomposition.decompose import GaussPyDecompose

        decompose = GaussPyDecompose()
        decompose.path_to_pickle_file = self.path_type(self.prepared)
        decompose.alpha1, decompose.alpha2 = 2.58, 5.14
        decompose.use_ncpus, decompose.log_output, decompose.verbose = 1, False, False
        return decompose

    @cached_property
    def _decompositions(self):
        #  one instance for both runs: settings like 'improve_fitting' may be changed between runs
        decompose = self.decompose_settings()
        paths = {}
        for suffix, improve_fitting in [("_g", False), ("_g+", True)]:
            decompose.suffix, decompose.improve_fitting = suffix, improve_fitting
            decompose.decompose()
            paths[suffix] = self.path_decomposed(f"{suffix}_fit_fin")
        return paths

    @property
    def decomposed_g(self):
        return self._decompositions["_g"]

    @property
    def decomposed(self):
        return self._decompositions["_g+"]

    def spatial_fitting(self, path_to_decomp_file, **settings):
        from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

        sp = SpatialFitting()
        sp.path_to_pickle_file = self.path_type(self.prepared)
        sp.path_to_decomp_file = self.path_type(path_to_decomp_file)
        sp.use_ncpus, sp.log_output, sp.verbose = 1, True, True
        for key, value in settings.items():
            setattr(sp, key, value)
        return sp

    def phase_1_settings(self):
        return self.spatial_fitting(
            self.decomposed,
            refit_blended=True,
            refit_neg_res_peak=True,
            refit_broad=True,
            flag_residual=True,
            refit_residual=True,
            refit_ncomps=True,
        )

    @cached_property
    def phase_1(self):
        sp = self.phase_1_settings()
        sp.spatial_fitting()
        self.refitting_iteration_phase_1 = sp.refitting_iteration
        return self.path_decomposed("_g+_fit_fin_sf-p1")

    @cached_property
    def phase_2(self):
        sp = self.spatial_fitting(
            self.phase_1,
            refit_blended=False,
            refit_neg_res_peak=False,
            refit_broad=False,
            refit_residual=False,
            refit_ncomps=True,
        )
        sp.spatial_fitting(continuity=True)
        self.refitting_iteration_phase_2 = sp.refitting_iteration
        return self.path_decomposed("_g+_fit_fin_sf-p2")


@pytest.fixture(scope="session")
def grs_5x5(tmp_path_factory):
    return GrsPipeline("grs-test_field_5x5", tmp_path_factory.mktemp("grs_5x5"))


@pytest.fixture(scope="session")
def grs_10x10(tmp_path_factory):
    return GrsPipeline("grs-test_field_10x10", tmp_path_factory.mktemp("grs_10x10"), path_type=str)


@pytest.fixture(scope="session")
def grs_5x5_phase_2(grs_5x5):
    """Paths of the 5x5 GRS field's prepared, decomposed (g+), phase 1 and phase 2 pickles, built from scratch."""
    return {key: getattr(grs_5x5, key) for key in ["prepared", "decomposed", "phase_1", "phase_2"]}
