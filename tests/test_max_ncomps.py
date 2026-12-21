"""The 'max_ncomps' setting caps the number of fit components per spectrum."""

import pickle

import pytest

from gausspyplus.decomposition.gp_plus import _remove_components_above_max_ncomps

#  [amp1, amp2, amp3, amp4, fwhm1, ..., mean1, ...]; integrated intensities increase from component 0 to 3
PARAMS = [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0, 10.0, 20.0, 30.0, 40.0]


@pytest.mark.parametrize(
    "ncomps_max, already_removed, expected",
    [
        (4, [], []),
        (2, [], [0, 1]),  # the components with the smallest integrated intensity go first
        (2, [3], [3, 0]),  # components that failed an earlier quality check count towards the cap
        (3, [2], [2]),  # ... so nothing else is removed once the cap is met
    ],
)
def test_remove_components_above_max_ncomps(ncomps_max, already_removed, expected):
    remove_indices, _ = _remove_components_above_max_ncomps(
        params_fit=PARAMS, ncomps_max=ncomps_max, remove_indices=list(already_removed), quality_control=[]
    )
    assert [int(i) for i in remove_indices] == expected


def test_decomposition_round_with_max_ncomps(grs_5x5):
    max_ncomps = 2
    decompose = grs_5x5.decompose_settings()
    decompose.suffix, decompose.improve_fitting, decompose.max_ncomps = "_g+_max_ncomps", True, max_ncomps
    decompose.decompose()

    with open(grs_5x5.decomposed, "rb") as pfile:
        unlimited = pickle.load(pfile)["N_components"]
    with open(grs_5x5.path_decomposed("_g+_max_ncomps_fit_fin"), "rb") as pfile:
        capped = pickle.load(pfile)["N_components"]

    assert max(unlimited) > max_ncomps  # otherwise the cap is never tested
    assert max(capped) == max_ncomps
    assert all(n_capped <= min(n_unlimited, max_ncomps) for n_capped, n_unlimited in zip(capped, unlimited)), (
        unlimited,
        capped,
    )
