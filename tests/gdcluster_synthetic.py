"""Synthetic fields for unit tests of phase 3 (GDCluster) refitting.

Builds a small map of Gaussian spectra plus the matching decomposition dict, and a real ``SpatialFitting``
instance wired to them without any pickle files, so ``refit_spectrum_gdcluster`` can be run on hand-made cases.
Not a test module itself (no ``test_`` prefix).
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from gausspyplus.decomposition.decompose import GaussPyDecompose
from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model
from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

N_CHANNELS = 100
RMS = 0.1

#  One component: (amp, fwhm, mean), all in channels / intensity units.
Component = Tuple[float, float, float]


def gaussian_spectrum(components: Sequence[Component], rng: np.random.Generator, rms: float = RMS) -> np.ndarray:
    channels = np.arange(N_CHANNELS)
    if components:
        amps, fwhms, means = (np.array(x, dtype=float) for x in zip(*components))
        model = multi_component_gaussian_model(amps, fwhms, means, channels)
    else:
        model = np.zeros(N_CHANNELS)
    return model + rng.normal(0, rms, N_CHANNELS)


def make_spatial_fitting(
    shape: Tuple[int, int],
    data_components: Dict[Tuple[int, int], List[Component]],
    fit_components: Optional[Dict[Tuple[int, int], Optional[List[Component]]]] = None,
    seed: int = 0,
    **settings,
) -> SpatialFitting:
    """A ``SpatialFitting`` instance on a synthetic ``shape`` map, ready for ``refit_spectrum_gdcluster``.

    :param data_components: Components in the *data* of each pixel (missing pixels: noise only).
    :param fit_components: Components in the *decomposition* of each pixel; defaults to ``data_components``.
        ``None`` for a pixel marks it as masked/NaN (``N_components = None``).
    :param settings: Attributes set on the instance (e.g. ``gdcluster_min_comp=3``).
    """
    rng = np.random.default_rng(seed)
    fit_components = data_components if fit_components is None else fit_components
    locations = [(y, x) for y in range(shape[0]) for x in range(shape[1])]

    decompose = GaussPyDecompose()
    decompose.snr_negative = decompose.snr
    decompose.snr_fit = decompose.snr / 2
    improve_fit_settings = decompose.fitting

    decomposition = {
        key: []
        for key in [
            "index_fit",
            "N_components",
            "amplitudes_fit",
            "fwhms_fit",
            "means_fit",
            "amplitudes_fit_err",
            "fwhms_fit_err",
            "means_fit_err",
            "best_fit_rchi2",
            "best_fit_aicc",
            "pvalue",
            "N_neg_res_peak",
            "N_blended",
        ]
    }
    decomposition["improve_fit_settings"] = improve_fit_settings
    data = []
    for index, loc in enumerate(locations):
        data.append(gaussian_spectrum(data_components.get(loc, []), rng))
        comps = fit_components.get(loc, [])
        decomposition["index_fit"].append(index)
        if comps is None:
            for key in decomposition:
                if key not in ("index_fit", "improve_fit_settings"):
                    decomposition[key].append(None)
            continue
        amps, fwhms, means = (list(x) for x in zip(*comps)) if comps else ([], [], [])
        decomposition["N_components"].append(len(comps))
        decomposition["amplitudes_fit"].append(amps)
        decomposition["fwhms_fit"].append(fwhms)
        decomposition["means_fit"].append(means)
        decomposition["amplitudes_fit_err"].append([0.01] * len(comps))
        decomposition["fwhms_fit_err"].append([0.1] * len(comps))
        decomposition["means_fit_err"].append([0.1] * len(comps))
        decomposition["best_fit_rchi2"].append(1.0)
        decomposition["best_fit_aicc"].append(0.0)
        decomposition["pvalue"].append(1.0)
        decomposition["N_neg_res_peak"].append(0)
        decomposition["N_blended"].append(0)

    sp = SpatialFitting()
    sp.shape = shape
    sp.location = locations
    sp.data = data
    sp.errors = [[RMS]] * len(locations)
    sp.channels = np.arange(N_CHANNELS)
    sp.signal_intervals = [[[0, N_CHANNELS]]] * len(locations)
    sp.noise_spike_intervals = [[]] * len(locations)
    sp.decomposition = decomposition
    sp.locations_refit = locations
    sp.gdcluster_neighbor_radius = 1.5
    for key, value in settings.items():
        setattr(sp, key, value)
    return sp


def index_of(sp: SpatialFitting, loc: Tuple[int, int]) -> int:
    return sp.location.index(loc)


def write_field_pickles(sp: SpatialFitting, dirpath) -> Tuple[str, str]:
    """Write the synthetic field of ``make_spatial_fitting`` as prepared/decomposed pickles under ``dirpath``.

    For end-to-end runs of ``SpatialFitting.spatial_fitting_gdcluster``, which reads its inputs from files.
    :return: (path_to_pickle_file, path_to_decomp_file)
    """
    import pickle
    from pathlib import Path

    dirpath = Path(dirpath)
    (dirpath / "gpy_prepared").mkdir(parents=True, exist_ok=True)
    (dirpath / "gpy_decomposed").mkdir(parents=True, exist_ok=True)
    prepared = {
        "data_list": sp.data,
        "error": sp.errors,
        "header": {"NAXIS1": sp.shape[1], "NAXIS2": sp.shape[0], "NAXIS3": N_CHANNELS},
        "location": sp.location,
        "signal_ranges": sp.signal_intervals,
        "noise_spike_ranges": sp.noise_spike_intervals,
    }
    path_prepared = dirpath / "gpy_prepared" / "synthetic.pickle"
    path_decomposed = dirpath / "gpy_decomposed" / "synthetic_g+_fit_fin.pickle"
    with open(path_prepared, "wb") as f:
        pickle.dump(prepared, f)
    with open(path_decomposed, "wb") as f:
        pickle.dump(sp.decomposition, f)
    return str(path_prepared), str(path_decomposed)
