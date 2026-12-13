import pickle

import numpy as np

from gausspyplus.processing.component_arrays import components_to_arrays
from gausspyplus.processing.finalize import Finalize


def test_components_to_arrays_agrees_with_table(grs_5x5_phase_2):
    """Same velocities, dispersions and amplitudes as Finalize.make_table (issue #17)."""
    arrays = components_to_arrays(grs_5x5_phase_2["phase_2"], grs_5x5_phase_2["prepared"])

    finalize = Finalize(
        path_to_pickle_file=grs_5x5_phase_2["prepared"],
        path_to_decomp_file=grs_5x5_phase_2["phase_2"],
    )
    finalize.use_ncpus = 1
    finalize.finalize_dct()
    table = finalize.make_table(save=False)

    assert arrays["n_components"].shape == (5, 5)
    assert arrays["n_components"].sum() == len(table)
    for key, column in [("amplitude", "amp"), ("velocity", "VLSR"), ("velocity_dispersion", "vel_disp")]:
        values = arrays[key][np.isfinite(arrays[key])]
        np.testing.assert_allclose(np.sort(values), np.sort(table[column]), rtol=1e-4)
    #  brightest component first
    assert np.all(np.nan_to_num(np.diff(arrays["amplitude"], axis=0)) <= 0)


def test_components_to_arrays_descending_velocity_axis(grs_5x5_phase_2, tmp_path):
    with open(grs_5x5_phase_2["prepared"], "rb") as file:
        prepared = pickle.load(file)
    prepared["header"] = prepared["header"].copy()
    prepared["header"]["CDELT3"] *= -1
    path = tmp_path / "prepared_descending.pickle"
    with open(path, "wb") as file:
        pickle.dump(prepared, file)

    arrays = components_to_arrays(grs_5x5_phase_2["phase_2"], path)

    assert np.all(arrays["velocity_dispersion"][np.isfinite(arrays["velocity_dispersion"])] > 0)
