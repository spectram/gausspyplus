import multiprocessing
import pickle

import numpy as np

from gausspyplus.parallel_processing import parallel_processing
from gausspyplus.processing.finalize import Finalize


def test_finalize_dct_uses_use_ncpus(grs_5x5_phase_2, monkeypatch):
    """Finalize.use_ncpus is passed on to the neighbour search inside finalize_dct (issue #17)."""
    used = []
    original = parallel_processing.func

    def spy(use_ncpus=None, function="noise"):
        used.append(use_ncpus)
        return original(use_ncpus=use_ncpus, function=function)

    monkeypatch.setattr(parallel_processing, "func", spy)
    n_processes = 1 if multiprocessing.cpu_count() < 2 else 2
    finalize = Finalize(
        path_to_pickle_file=grs_5x5_phase_2["prepared"],
        path_to_decomp_file=grs_5x5_phase_2["phase_2"],
    )
    finalize.use_ncpus = n_processes
    finalize.finalize_dct()

    assert used == [n_processes]
    assert len(finalize.decomposition["n_centroids"]) == finalize.length


def test_table_and_cube_on_descending_velocity_axis(grs_5x5_phase_2, tmp_path):
    """A negative CDELT3 must not flip the sign of widths, intensities or errors (issue #18)."""
    with open(grs_5x5_phase_2["prepared"], "rb") as file:
        prepared = pickle.load(file)
    prepared["header"] = prepared["header"].copy()
    prepared["header"]["CDELT3"] *= -1
    descending = tmp_path / "prepared_descending.pickle"
    with open(descending, "wb") as file:
        pickle.dump(prepared, file)

    tables, cubes = [], []
    for path in (grs_5x5_phase_2["prepared"], descending):
        finalize = Finalize(path_to_pickle_file=path, path_to_decomp_file=grs_5x5_phase_2["phase_2"])
        finalize.use_ncpus = 1
        finalize.finalize_dct()
        tables.append(finalize.make_table(save=False))
        cubes.append(finalize.make_cube(mode="integrated_intensity", save=False, get_data=True))

    #  the spectra are the same channel for channel, so only the centroid velocities may differ
    for column in ["vel_disp", "int_tot", "e_VLSR", "e_vel_disp", "e_int_tot"]:
        assert np.all(tables[1][column] >= 0), column
        np.testing.assert_allclose(tables[1][column], tables[0][column], err_msg=column)
    np.testing.assert_allclose(cubes[1], cubes[0])
