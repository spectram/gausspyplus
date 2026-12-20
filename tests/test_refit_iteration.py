"""'refit_iteration' is, per spectrum, the number of refits that were accepted and replaced the stored fit during
one spatial fitting run. It starts at zero in every run (it does not accumulate over phases 1 and 2), and a
spectrum with zero keeps the fit of the input file. Rejected refit attempts are not counted, and an accepted refit
may differ only marginally from the fit it replaces."""

import pickle
from collections import Counter

from gausspyplus.spatial_fitting.spatial_fitting import FIT_RESULT_KEYS, SpatialFitting


def load(path):
    with open(path, "rb") as pfile:
        return pickle.load(pfile)


def assert_unrefitted_spectra_are_unchanged(before, after):
    for index, count in enumerate(after["refit_iteration"]):
        if count == 0:
            for key in FIT_RESULT_KEYS:
                assert str(after[key][index]) == str(before[key][index]), (index, key)


def test_refit_iteration_counts_the_accepted_refits(grs_5x5, monkeypatch):
    accepted = Counter()
    store_fit_results = SpatialFitting._store_fit_results

    def count_and_store(self, index, fit_results):
        accepted[index] += 1
        store_fit_results(self, index, fit_results)

    monkeypatch.setattr(SpatialFitting, "_store_fit_results", count_and_store)

    sp = grs_5x5.phase_1_settings()
    sp.fin_filename = f"{grs_5x5.stem}_refit_iteration_sf-p1"
    sp.spatial_fitting()
    after = load(grs_5x5.path_decomposed("_refit_iteration_sf-p1"))

    assert accepted  # the field must contain spectra that get refit
    assert after["refit_iteration"] == [accepted[index] for index in range(len(after["index_fit"]))]
    assert_unrefitted_spectra_are_unchanged(load(grs_5x5.decomposed), after)


def test_refit_iteration_restarts_in_phase_2(grs_5x5):
    phase_1, phase_2 = load(grs_5x5.phase_1), load(grs_5x5.phase_2)
    #  phase 1 refits spectra of this field, phase 2 none: the phase 1 counts are not carried over
    assert sum(phase_1["refit_iteration"]) > 0
    assert sum(phase_2["refit_iteration"]) == 0
    assert_unrefitted_spectra_are_unchanged(phase_1, phase_2)
