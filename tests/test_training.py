"""pytest tests for the training stage (gradient descent for the AGD smoothing parameters)."""

import pickle

import numpy as np
import pytest

from gausspyplus.training import gradient_descent
from gausspyplus.training.training import GaussPyTraining


def _make_training_data(n_spectra=3, n_channels=200):
    """Synthetic training set: one clean Gaussian component per spectrum."""
    x_values = np.arange(n_channels, dtype=float)
    rng = np.random.default_rng(0)
    amp, mean, fwhm = 1.0, 100.0, 12.0
    stddev = fwhm / gradient_descent.CONVERSION_STD_TO_FWHM
    data_list, means, fwhms, amps = [], [], [], []
    for _ in range(n_spectra):
        spectrum = amp * np.exp(-((x_values - mean) ** 2) / (2 * stddev**2))
        data_list.append(spectrum + rng.normal(0, 0.05, n_channels))
        means.append([mean])
        fwhms.append([fwhm])
        amps.append([amp])
    return {
        "data_list": data_list,
        "error": [0.05] * n_spectra,
        "x_values": x_values,
        "means": means,
        "fwhms": fwhms,
        "amplitudes": amps,
    }


def test_single_training_example_recovers_component():
    """Run the real AGD decomposition on one synthetic spectrum (no multiprocessing)."""
    training_data = _make_training_data()
    kwargs = {
        "j": 0,
        "vel": training_data["x_values"],
        "data": training_data["data_list"],
        "errors": [np.ones(len(training_data["x_values"])) * err for err in training_data["error"]],
        "alpha1": 2.0,
        "alpha2": 6.0,
        "plot": False,
        "verbose": False,
        "SNR_thresh": 3.0,
        "SNR2_thresh": 3.0,
        "phase": "two",
        "means": training_data["means"],
        "FWHMs": training_data["fwhms"],
        "amps": training_data["amplitudes"],
    }
    n_correct, n_guess, n_true = gradient_descent.single_training_example(kwargs)
    assert n_true == 1
    assert n_correct == 1


def test_train_convergence_logic():
    """Exercise the gradient-descent loop and convergence bookkeeping with a cheap analytic objective."""

    def fake_objective(alpha1, alpha2, training_data, **kwargs):
        return -np.log(1.0 / (1.0 + (alpha1 - 2.5) ** 2 + 0.5 * (alpha2 - 5.0) ** 2))

    alpha1, alpha2, gd = gradient_descent.train(
        objective_function=fake_objective,
        training_data=_make_training_data(),
        alpha1_initial=2.0,
        alpha2_initial=6.0,
        iterations=60,
        learning_rate=0.5,
        window_size=3,
        iterations_for_convergence=2,
        phase="two",
        verbose=False,
    )
    assert np.isfinite(alpha1) and np.isfinite(alpha2)
    assert abs(alpha1 - 2.5) < 1.0


def test_objective_function_with_varying_number_of_components():
    """Training sets are ragged (a different number of components per spectrum), which numpy >= 1.24 refuses to turn
    into an array implicitly. Run the real objective function, pool included, on such a set."""
    training_data = _make_training_data(n_spectra=2)
    x_values = training_data["x_values"]
    stddev = 12.0 / gradient_descent.CONVERSION_STD_TO_FWHM
    training_data["data_list"][1] = training_data["data_list"][1] + np.exp(-((x_values - 40.0) ** 2) / (2 * stddev**2))
    training_data["means"][1] = [40.0, 100.0]
    training_data["fwhms"][1] = [12.0, 12.0]
    training_data["amplitudes"][1] = [1.0, 1.0]

    cost = gradient_descent.objective_function(
        alpha1=2.0,
        alpha2=6.0,
        training_data=training_data,
        SNR_thresh=3.0,
        SNR2_thresh=3.0,
        phase="two",
        data=training_data["data_list"],
        errors=[np.ones(len(x_values)) * err for err in training_data["error"]],
        means=training_data["means"],
        vel=x_values,
        FWHMs=training_data["fwhms"],
        amps=training_data["amplitudes"],
        use_ncpus=1,
    )
    #  cost = -log(accuracy), zero when all three components are recovered and nothing else is guessed
    assert cost == pytest.approx(0.0)


def test_training_stage_uses_use_ncpus(monkeypatch, tmp_path):
    """GaussPyTraining.use_ncpus reaches the pool opened for each objective evaluation (issue #17)."""
    pool_sizes = []

    class FakePool:
        def __init__(self, processes, initializer=None):
            pool_sizes.append(processes)

        def map(self, func, params):
            #  (N correct, N guessed, N true) with a perfect score, so the gradient is zero
            return [(1, 1, 1) for _ in params]

        def close(self):
            pass

    monkeypatch.setattr(gradient_descent.multiprocessing, "Pool", FakePool)
    path = tmp_path / "training_set.pickle"
    with open(path, "wb") as file:
        pickle.dump(_make_training_data(), file)

    training = GaussPyTraining()
    training.path_to_training_set = path
    training.log_output, training.verbose = False, False
    training.use_ncpus = 2
    alpha1, alpha2 = training.training()

    #  the trained values are returned (issue #17)
    assert (alpha1, alpha2) == (training.alpha1_initial, training.alpha2_initial)

    assert pool_sizes and set(pool_sizes) == {2}
