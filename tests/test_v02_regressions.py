"""Behaviours of v0.2 that the refactoring had lost (issue #28), each checked against the v0.2 code."""

import numpy as np
import pytest

from gausspyplus.decomposition.agd_decomposer import AGD
from gausspyplus.decomposition.decompose import GaussPyDecompose
from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model

from .gdcluster_synthetic import RMS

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
