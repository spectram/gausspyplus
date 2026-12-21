"""Behaviours of v0.2 that the refactoring had lost (issue #28), each checked against the v0.2 code."""

import numpy as np
import pytest

from gausspyplus.decomposition.agd_decomposer import AGD
from gausspyplus.decomposition.decompose import GaussPyDecompose
from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model
from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

from .gdcluster_synthetic import RMS, make_spatial_fitting

CHANNELS = np.arange(200)


def improve_fit_settings():
    decompose = GaussPyDecompose()
    decompose.snr_negative, decompose.snr_fit = decompose.snr, decompose.snr / 2
    settings = decompose.fitting
    settings.max_amp = 20.0
    return settings


@pytest.mark.parametrize("dip_width, n_expected", [(1, 0), (4, 1)])
def test_decompose_counts_only_significant_negative_residuals(dip_width, n_expected):
    """A one-channel dip passes the S/N limit of 3 but not the significance limit of 5: it is not a feature."""
    settings = improve_fit_settings()
    settings.refit_neg_res_peak = settings.refit_broad = settings.refit_blended = False
    data = multi_component_gaussian_model([2.0], [30.0], [100.0], CHANNELS)
    data[100 : 100 + dip_width] -= np.linspace(4.5, 4, dip_width) * RMS
    errors = np.full(CHANNELS.size, RMS)

    result = AGD(CHANNELS, data, errors, settings_improve_fit=settings, alpha1=10, SNR_thresh=3.0, SNR2_thresh=3.0)

    assert result["N_components"] == 1
    assert result["N_neg_res_peak"] == n_expected


#  Pixel (0, 0) has a double peak fitted by one broad component, which leaves a negative residual at channel 30, and
#  a well fitted component at channel 80.
DOUBLE_PEAK = [(2.0, 6.0, 24.0), (2.0, 6.0, 36.0), (2.0, 5.0, 80.0)]
BAD_FIT = [(1.6, 20.0, 30.0), (2.0, 5.0, 80.0)]


def refit_interval_residual(sp):
    amps, fwhms, means = (sp.decomposition[f"{key}_fit"][0] for key in ("amplitudes", "fwhms", "means"))
    return sp._get_refit_interval(sp.data[0], RMS, amps, fwhms, means, flag="residual")


def test_phase_1_locates_negative_residual():
    """Only the interval of the component that causes the negative residual is replaced, not the whole spectrum."""
    sp = make_spatial_fitting((1, 1), {(0, 0): DOUBLE_PEAK}, {(0, 0): BAD_FIT})

    assert refit_interval_residual(sp) == [10.0, 50.0]


def test_phase_1_negative_residual_without_significant_feature():
    """Files decomposed before the count used the significance can flag a spectrum that has no significant feature."""
    sp = make_spatial_fitting((1, 1), {(0, 0): BAD_FIT})

    assert refit_interval_residual(sp) == [0, 99]


@pytest.mark.parametrize("check_settings", ["_check_settings", "_check_settings_gdcluster"])
def test_flags_follow_refit_settings(check_settings):
    sp = SpatialFitting("prepared.pickle", "gpy_decomposed/decomposed.pickle")
    sp.phase_two, sp.gdcluster_neighbor_radius = False, 2
    sp.refit_broad = sp.refit_blended = False
    sp.refit_residual, sp.flag_residual = False, True  # an explicit value is kept
    getattr(sp, check_settings)()

    flags = {name: getattr(sp, f"flag_{name}") for name in ["blended", "neg_res_peak", "broad", "rchi2", "residual"]}
    assert flags == {"blended": False, "neg_res_peak": True, "broad": False, "rchi2": False, "residual": True}


def test_flag_ncomps_does_not_follow_refit_ncomps():
    """Until phase 1 can work without 'flag_ncomps' (open question on #28), it has to be switched off explicitly."""
    sp = SpatialFitting("prepared.pickle", "gpy_decomposed/decomposed.pickle")
    sp.phase_two, sp.refit_ncomps = False, False
    sp._check_settings()

    assert sp.flag_ncomps is True
