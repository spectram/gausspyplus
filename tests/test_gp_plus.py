import numpy as np

from gausspyplus.decomposition import gp_plus
from gausspyplus.decomposition.decompose import GaussPyDecompose
from gausspyplus.definitions.model import Model
from gausspyplus.definitions.spectrum import Spectrum


def test_negative_residual_without_matching_component_keeps_the_model(monkeypatch):
    """A negative residual feature that no fit component contains is skipped; this used to raise
    UnboundLocalError (issue #17), and the batch wrapper then blanked the whole spectrum."""
    channels = np.arange(100)
    model = Model(spectrum=Spectrum(intensity_values=np.zeros(100), channels=channels, rms_noise=0.1))
    model.parameters = [1.0, 5.0, 50.0]
    monkeypatch.setattr(gp_plus, "_get_initial_guesses", lambda **kwargs: ([1.0], [4.0], [50]))
    monkeypatch.setattr(gp_plus, "_check_which_gaussian_contains_feature", lambda **kwargs: None)

    result = gp_plus.check_for_negative_residual(model=model, settings_improve_fit=GaussPyDecompose().fitting)

    assert result is model
    assert not result.new_best_fit
    assert result.parameters == [1.0, 5.0, 50.0]
