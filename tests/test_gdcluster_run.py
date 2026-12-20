"""End-to-end tests of ``SpatialFitting.spatial_fitting_gdcluster`` (phase 3) on small synthetic fields."""

import pickle
from collections import Counter

import numpy as np
import pytest

import gausspyplus.spatial_fitting.gdcluster as gdcluster
from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

from tests.gdcluster_synthetic import make_spatial_fitting, write_field_pickles

LINE = (1.0, 8.0, 50.0)


def make_run(tmp_path, shape, data_components, fit_components=None, **settings):
    """A fresh ``SpatialFitting`` reading a synthetic field from pickles, as a user would run phase 3."""
    field = make_spatial_fitting(shape, data_components=data_components, fit_components=fit_components)
    path_prepared, path_decomposed = write_field_pickles(field, tmp_path)
    sp = SpatialFitting()
    sp.path_to_pickle_file = path_prepared
    sp.path_to_decomp_file = path_decomposed
    sp.use_ncpus = 1
    sp.log_output = False
    sp.verbose = False
    sp.refit_gdcluster = True
    sp.gdcluster_neighbor_radius = 1.5
    for key, value in settings.items():
        setattr(sp, key, value)
    return sp


def load_output(sp):
    with open(f"{sp.decomp_dirname}/{sp.fin_filename}.pickle", "rb") as f:
        return pickle.load(f)


@pytest.fixture
def refit_calls(monkeypatch):
    """Record (pass number, index) of every phase 3 refit (``use_ncpus=1`` runs in this process)."""
    calls = []
    original = gdcluster.refit_spectrum_gdcluster

    def recording(self, index, i):
        calls.append((self._gdcluster_pass, index))
        return original(self, index=index, i=i)

    monkeypatch.setattr(gdcluster, "refit_spectrum_gdcluster", recording)
    return calls


def test_second_pass_refits_only_neighbors_of_changed_fits(tmp_path, refit_calls, monkeypatch):
    #  Start from a converged phase 3 result (refitting it again changes nothing beyond float noise), then add
    #  an unsupported component to pixel (0, 0). Pass 1 refits all 25 spectra and changes only a few; pass 2
    #  must refit exactly the spectra next to those, not all 25.
    pixels = [(y, x) for y in range(5) for x in range(5)]
    sp = make_run(tmp_path, (5, 5), {loc: [LINE] for loc in pixels}, gdcluster_min_comp=2)
    sp.spatial_fitting_gdcluster()
    converged = load_output(sp)
    converged["amplitudes_fit"][0] = list(converged["amplitudes_fit"][0]) + [0.5]
    converged["fwhms_fit"][0] = list(converged["fwhms_fit"][0]) + [6.0]
    converged["means_fit"][0] = list(converged["means_fit"][0]) + [20.0]
    converged["means_fit_err"][0] = list(converged["means_fit_err"][0]) + [0.1]
    converged["N_components"][0] += 1
    with open(tmp_path / "gpy_decomposed" / "perturbed.pickle", "wb") as f:
        pickle.dump(converged, f)

    selections = []
    original = SpatialFitting._indices_with_changed_neighbors

    def recording(self, indices, changed_indices):
        selected = original(self, indices, changed_indices)
        selections.append((list(changed_indices), selected.tolist()))
        return selected

    monkeypatch.setattr(SpatialFitting, "_indices_with_changed_neighbors", recording)
    refit_calls.clear()
    sp2 = SpatialFitting()
    sp2.path_to_pickle_file = sp.path_to_pickle_file
    sp2.path_to_decomp_file = str(tmp_path / "gpy_decomposed" / "perturbed.pickle")
    sp2.use_ncpus, sp2.log_output, sp2.verbose = 1, False, False
    sp2.refit_gdcluster, sp2.gdcluster_neighbor_radius = True, 1.5
    sp2.gdcluster_min_comp, sp2.gdcluster_max_iterations = 2, 2
    sp2.spatial_fitting_gdcluster()

    pass_1 = [index for p, index in refit_calls if p == 1]
    pass_2 = sorted(index for p, index in refit_calls if p == 2)
    assert len(pass_1) == 25
    (changed_in_pass_1, selected_for_pass_2) = selections[0]
    assert 0 in changed_in_pass_1
    assert 0 < len(pass_2) < 25
    assert pass_2 == sorted(selected_for_pass_2)
    assert load_output(sp2)["N_components"][0] == 1  # the unsupported component was removed


def test_indices_with_changed_neighbors_selects_the_neighbourhood():
    sp = make_spatial_fitting((5, 5), data_components={}, gdcluster_neighbor_radius=1.5)
    indices = np.arange(25)
    #  Only the centre (index 12) changed: its 8 neighbours are selected, not the centre itself or the border.
    selected = sp._indices_with_changed_neighbors(indices, [12])
    assert sorted(selected.tolist()) == [6, 7, 8, 11, 13, 16, 17, 18]
    assert sp._indices_with_changed_neighbors(indices, []).size == 0


def test_fit_changed_ignores_float_noise_and_component_order():
    sp = make_spatial_fitting((1, 1), data_components={}, fit_components={(0, 0): [LINE, (0.5, 6.0, 20.0)]})
    same_reordered = {
        "N_components": 2,
        "amplitudes_fit": [0.5, 1.0 + 1e-12],
        "fwhms_fit": [6.0, 8.0],
        "means_fit": [20.0, 50.0],
    }
    moved = {**same_reordered, "means_fit": [20.0, 51.0]}
    fewer = {"N_components": 1, "amplitudes_fit": [1.0], "fwhms_fit": [8.0], "means_fit": [50.0]}
    assert not sp._gdcluster_fit_changed(0, same_reordered)
    assert sp._gdcluster_fit_changed(0, moved)
    assert sp._gdcluster_fit_changed(0, fewer)


def test_rerun_on_phase_3_output_is_named_sf_p3(tmp_path):
    sp = SpatialFitting()
    sp.path_to_pickle_file = "x.pickle"
    sp.path_to_decomp_file = str(tmp_path / "field_g+_fit_fin_sf-p3.pickle")
    sp.gdcluster_neighbor_radius = 2.0
    sp._check_settings_gdcluster()
    assert sp.fin_filename == "field_g+_fit_fin_sf-p3"


@pytest.mark.parametrize("radius", [0.5, 0.99])
def test_radius_below_one_pixel_is_rejected(radius):
    sp = SpatialFitting()
    sp.path_to_pickle_file = "x.pickle"
    sp.path_to_decomp_file = "field_g+_fit_fin.pickle"
    sp.gdcluster_neighbor_radius = radius
    with pytest.raises(ValueError, match="below 1"):
        sp._check_settings_gdcluster()


def test_switch_off_warns_and_runs(tmp_path, capsys, refit_calls):
    pixels = [(y, x) for y in range(3) for x in range(3)]
    sp = make_run(tmp_path, (3, 3), {loc: [LINE] for loc in pixels}, refit_gdcluster=False)
    sp.verbose = True
    sp.spatial_fitting_gdcluster()
    assert "'refit_gdcluster' is False" in capsys.readouterr().out
    assert len(refit_calls) == 9


def test_small_radius_warns_that_phase_3_changes_nothing(tmp_path, capsys, refit_calls):
    pixels = [(y, x) for y in range(3) for x in range(3)]
    sp = make_run(tmp_path, (3, 3), {loc: [LINE] for loc in pixels}, gdcluster_neighbor_radius=1.0)
    sp.verbose = True
    sp.spatial_fitting_gdcluster()
    assert "at most 4 neighbours, fewer than 'gdcluster_min_comp' = 6" in capsys.readouterr().out


def test_parallel_run_matches_serial_run(tmp_path):
    #  Passes read a frozen snapshot, so the result must not depend on use_ncpus.
    pixels = [(y, x) for y in range(4) for x in range(4)]
    data = {loc: [LINE] for loc in pixels}
    fits = {loc: [LINE] for loc in pixels}
    fits[(0, 0)] = [LINE, (0.5, 6.0, 20.0)]
    outputs = []
    for use_ncpus in [1, 2]:
        sp = make_run(tmp_path / f"ncpus_{use_ncpus}", (4, 4), data, fits, gdcluster_min_comp=2, use_ncpus=use_ncpus)
        sp.spatial_fitting_gdcluster()
        outputs.append(load_output(sp))
    for key in ["N_components", "amplitudes_fit", "fwhms_fit", "means_fit", "best_fit_aicc"]:
        assert outputs[0][key] == outputs[1][key], key


def test_pixel_range_includes_empty_sightlines(tmp_path, capsys):
    #  The centre's data has the line but its fit is empty (0 components); all 8 neighbours have it. With a
    #  pixel_range set, the empty sightline must still be refit and gain the line (#13, S9).
    pixels = [(y, x) for y in range(3) for x in range(3)]
    data = {loc: [LINE] for loc in pixels}
    fits = {loc: [LINE] for loc in pixels}
    fits[(1, 1)] = []
    sp = make_run(tmp_path, (3, 3), data, fits, pixel_range={"y": [0, 3], "x": [0, 3]})
    sp.verbose = True

    sp.spatial_fitting_gdcluster()

    assert load_output(sp)["N_components"][4] == 1
    #  Every pixel of a 3x3 map has fewer than min_comp = 6 neighbours except the centre (8).
    assert "8 spectra had fewer available neighbors than 'gdcluster_min_comp' = 6" in capsys.readouterr().out


def test_output_records_fit_quality_before_phase_3(tmp_path):
    #  The _sf-p3 pickle keeps each spectrum's AICc and rchi2 from the input file (#14, S8).
    pixels = [(y, x) for y in range(3) for x in range(3)]
    sp = make_run(tmp_path, (3, 3), {loc: [LINE] for loc in pixels})
    with open(sp.path_to_decomp_file, "rb") as f:
        before = pickle.load(f)

    sp.spatial_fitting_gdcluster()

    output = load_output(sp)
    assert output["best_fit_aicc_pre_p3"] == before["best_fit_aicc"]
    assert output["best_fit_rchi2_pre_p3"] == before["best_fit_rchi2"]
    assert output["best_fit_aicc"] != before["best_fit_aicc"]  # the centre was refit
    assert output["refit_iteration_pre_p3"] is None  # the synthetic input has no refit history
