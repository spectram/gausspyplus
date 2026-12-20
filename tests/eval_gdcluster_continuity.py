"""Evaluation: what does phase 3 (GDCluster) change, compared with phases 1/2 and with a plain refit?

Manual/benchmark script -- NOT a pytest test (pytest only collects ``test_*`` files). Run directly:

    poetry run python tests/eval_gdcluster_continuity.py [output directory]

Outputs go to a fresh temporary directory unless one is given.

**Synthetic field.** A 9x9 map whose *spectra* (not the fit results) carry the test cases, so every method
sees the same data and has to find them itself:

- a coherent line everywhere, with a smoothly varying velocity (truth known);
- a weak, coherent second line everywhere (2.5 rms, FWHM 8 channels) that the decomposition misses in about
  40 % of the pixels;
- a spatially isolated, narrow feature at a few interior pixels: real signal in that spectrum, but with no
  neighbour support. The consensus method of Liu & Du 2025 (Sect. 2.2) is designed to remove such
  components; whether that is right for real data is a science choice.

**Arms**, all starting from the same GaussPy+ decomposition of that data:

1. the raw decomposition;
2. phase 1, then phase 1+2 (Riener+ 2019);
3. phase 3 alone, and phase 3 after phase 2;
4. a *control*: every spectrum refit once from its own components with the standard GaussPy+ fit (quality
   control and residual-peak search) but no neighbour information. Phase 3 refits every spectrum too, so any
   gain of phase 3 over the control is due to the neighbour consensus, not to refitting as such (review S7).

**Metrics:** component-count jump rate (the function phases 1/2 use for their own flag); centroid smoothness
from the *brightest* component of each pixel; recovery of the truth (main-line velocity error, second line
found, isolated feature kept); sum of AICc and mean rchi2, and the number of spectra whose AICc got worse
than in the raw decomposition.

The same arms (without truth metrics) are run on the 5x5 GRS test field.
"""

import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

from gausspyplus.spatial_fitting.grouping import get_neighbors
from gausspyplus.spatial_fitting.ndimage_functions import number_of_component_jumps

ROOT = Path(os.path.realpath(__file__)).parents[1]
RANDOM_SEED = 42
N_CHANNELS = 100
RMS = 0.05
RADIUS = 2.5

MAIN_AMP, MAIN_FWHM = 1.0, 4.0
SECOND_AMP, SECOND_FWHM, SECOND_MEAN = 2.5 * RMS, 8.0, 80.0
ISOLATED_AMP, ISOLATED_FWHM, ISOLATED_MEAN = 0.4, 2.5, 15.0


def gaussian(amp, fwhm, mean, channels):
    return amp * np.exp(-4 * np.log(2) * (channels - mean) ** 2 / fwhm**2)


def build_synthetic_field(ny: int = 9, nx: int = 9):
    """Prepared-pickle dict plus the truth: main-line means and the pixels with an isolated feature."""
    rng = np.random.default_rng(RANDOM_SEED)
    channels = np.arange(N_CHANNELS)
    interior = [(y, x) for y in range(2, ny - 2) for x in range(2, nx - 2)]
    isolated = [interior[i] for i in rng.choice(len(interior), size=4, replace=False)]

    data_list, location, true_mean = [], [], {}
    for y in range(ny):
        for x in range(nx):
            mean = 40.0 + 0.5 * y + 0.3 * x
            true_mean[(y, x)] = mean
            spectrum = gaussian(MAIN_AMP, MAIN_FWHM, mean, channels)
            spectrum += gaussian(SECOND_AMP, SECOND_FWHM, SECOND_MEAN, channels)
            if (y, x) in isolated:
                spectrum += gaussian(ISOLATED_AMP, ISOLATED_FWHM, ISOLATED_MEAN, channels)
            data_list.append(spectrum + rng.normal(0, RMS, N_CHANNELS))
            location.append((y, x))

    prepared = {
        "data_list": data_list,
        "x_values": channels,
        "error": [[RMS]] * len(data_list),
        "index": list(range(len(data_list))),
        "location": location,
        "signal_ranges": [None] * len(data_list),
        "noise_spike_ranges": [None] * len(data_list),
        "nan_mask": np.zeros((N_CHANNELS, ny, nx), dtype=bool),
        "header": {"NAXIS1": nx, "NAXIS2": ny, "NAXIS3": N_CHANNELS},
        "testing": False,
    }
    return prepared, true_mean, isolated


#  --------------------------------------------------------------------------------------------
#  Metrics
#  --------------------------------------------------------------------------------------------


def component_count_jump_rate(n_components: list, shape, max_jump_comps: int = 1) -> float:
    """Fraction of valid pixels with a component-count jump to an immediate neighbour (phases 1/2's own test)."""
    ncomps = np.array([np.nan if n is None else n for n in n_components], dtype=float).reshape(shape)
    jumps = ndimage.generic_filter(
        input=ncomps,
        function=number_of_component_jumps,
        footprint=np.ones((3, 3)),
        mode="reflect",
        cval=np.nan,
        extra_arguments=(max_jump_comps,),
    )
    valid = ~np.isnan(ncomps)
    return float(np.mean(jumps.flatten()[valid.flatten()] > 0)) if valid.any() else float("nan")


def brightest_means(decomposition: dict) -> np.ndarray:
    """Mean of each pixel's highest-amplitude component (NaN without components)."""
    values = np.full(len(decomposition["means_fit"]), np.nan)
    for i, (amps, means) in enumerate(zip(decomposition["amplitudes_fit"], decomposition["means_fit"])):
        if amps:
            values[i] = means[int(np.argmax(amps))]
    return values


def centroid_smoothness(decomposition: dict, shape) -> float:
    """Mean |difference| between each pixel's brightest-component mean and its 8 neighbours' (channels)."""
    values = brightest_means(decomposition)
    diffs = []
    for i, value in enumerate(values):
        if np.isnan(value):
            continue
        neighbor_values = values[get_neighbors(location=np.unravel_index(i, shape), shape=shape)]
        neighbor_values = neighbor_values[~np.isnan(neighbor_values)]
        if neighbor_values.size:
            diffs.append(np.mean(np.abs(neighbor_values - value)))
    return float(np.mean(diffs)) if diffs else float("nan")


def has_component_near(decomposition: dict, i: int, mean: float, tolerance: float = 3.0) -> bool:
    return any(abs(m - mean) < tolerance for m in (decomposition["means_fit"][i] or []))


def fit_quality(decomposition: dict, reference: dict) -> str:
    aicc = np.array([np.nan if a is None else a for a in decomposition["best_fit_aicc"]], dtype=float)
    aicc_ref = np.array([np.nan if a is None else a for a in reference["best_fit_aicc"]], dtype=float)
    rchi2 = [r for r in decomposition["best_fit_rchi2"] if r is not None]
    n_worse = int(np.sum(aicc > aicc_ref + 0.1))  # ignore solver noise; meaningful AICc differences are >= 2
    return f"sum AICc {np.nansum(aicc):10.1f}  mean rchi2 {np.mean(rchi2):5.3f}  AICc worse than raw: {n_worse:3d}"


def report(label, decomposition, reference, shape, truth=None) -> None:
    line = (
        f"{label:<24s} ncomps {sum(n for n in decomposition['N_components'] if n is not None):4d}  "
        f"jumps {component_count_jump_rate(decomposition['N_components'], shape):6.1%}  "
        f"smooth {centroid_smoothness(decomposition, shape):6.3f} ch  {fit_quality(decomposition, reference)}"
    )
    if truth is not None:
        true_mean, isolated, location = truth
        n = len(location)
        dv = np.nanmean(np.abs(brightest_means(decomposition) - np.array([true_mean[loc] for loc in location])))
        second = np.mean([has_component_near(decomposition, i, SECOND_MEAN) for i in range(n)])
        kept = sum(has_component_near(decomposition, location.index(loc), ISOLATED_MEAN) for loc in isolated)
        line += f"\n{'':<24s} |dv| main line {dv:5.3f} ch  second line found {second:6.1%}  "
        line += f"isolated feature kept {kept}/{len(isolated)}"
    print(line)


#  --------------------------------------------------------------------------------------------
#  Arms
#  --------------------------------------------------------------------------------------------


def spatial_fitting(prepared_path, decomp_path, fin_filename, **settings):
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting

    sp = SpatialFitting()
    sp.path_to_pickle_file = prepared_path
    sp.path_to_decomp_file = decomp_path
    sp.fin_filename = fin_filename
    sp.use_ncpus, sp.log_output, sp.verbose = 1, False, False
    for key, value in settings.items():
        setattr(sp, key, value)
    return sp


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def control_refit(prepared_path, decomp_path, out_path) -> None:
    """Refit every spectrum once from its own components, with the standard GaussPy+ fit and no neighbours."""
    from gausspyplus.definitions.spectrum import Spectrum

    sp = spatial_fitting(prepared_path, decomp_path, "control", gdcluster_neighbor_radius=RADIUS)
    sp._check_settings_gdcluster()
    sp._initialize()
    keys = [
        "amplitudes_fit",
        "fwhms_fit",
        "means_fit",
        "amplitudes_fit_err",
        "fwhms_fit_err",
        "means_fit_err",
        "best_fit_rchi2",
        "best_fit_aicc",
        "N_components",
        "pvalue",
        "N_neg_res_peak",
        "N_blended",
    ]
    for index in sp.decomposition["index_fit"]:
        amps = sp.decomposition["amplitudes_fit"][index]
        if not amps:
            continue
        fit_components = {
            str(c + 1): {
                "amp_ini": amp,
                "fwhm_ini": fwhm,
                "mean_ini": mean,
                "amp_bounds": [0.0, None],
                "fwhm_bounds": [0.0, None],
                "mean_bounds": [0.0, float(N_CHANNELS if sp.channels is None else sp.channels[-1])],
            }
            for c, (amp, fwhm, mean) in enumerate(
                zip(amps, sp.decomposition["fwhms_fit"][index], sp.decomposition["means_fit"][index])
            )
        }
        spectrum = Spectrum(
            intensity_values=sp.data[index],
            channels=sp.channels,
            rms_noise=sp.errors[index][0],
            signal_intervals=sp.signal_intervals[index],
            noise_spike_intervals=sp.noise_spike_intervals[index],
        )
        fit_results = sp._gaussian_fitting(spectrum=spectrum, fit_components=fit_components)
        if fit_results is not None:
            for key in keys:
                sp.decomposition[key][index] = fit_results[key]
    with open(out_path, "wb") as f:
        pickle.dump(sp.decomposition, f, protocol=2)


def run_arms(prepared_path, raw_path, shape, truth=None) -> None:
    decomposed_dir = Path(raw_path).parent
    raw = load(raw_path)
    report("raw decomposition", raw, raw, shape, truth)

    phase_1_settings = dict(
        refit_blended=True,
        refit_neg_res_peak=True,
        refit_broad=True,
        flag_residual=True,
        refit_residual=True,
        refit_ncomps=True,
    )
    spatial_fitting(prepared_path, raw_path, "eval_sf-p1", **phase_1_settings).spatial_fitting()
    report("phase 1", load(decomposed_dir / "eval_sf-p1.pickle"), raw, shape, truth)

    spatial_fitting(
        prepared_path,
        decomposed_dir / "eval_sf-p1.pickle",
        "eval_sf-p2",
        refit_blended=False,
        refit_neg_res_peak=False,
        refit_broad=False,
        refit_residual=False,
        refit_ncomps=True,
    ).spatial_fitting(continuity=True)
    report("phase 1+2", load(decomposed_dir / "eval_sf-p2.pickle"), raw, shape, truth)

    for label, source, name in [
        ("phase 3 (from raw)", raw_path, "eval_raw_sf-p3"),
        ("phase 1+2+3", decomposed_dir / "eval_sf-p2.pickle", "eval_p2_sf-p3"),
    ]:
        sp = spatial_fitting(prepared_path, source, name, refit_gdcluster=True, gdcluster_neighbor_radius=RADIUS)
        sp.spatial_fitting_gdcluster()
        report(label, load(decomposed_dir / f"{name}.pickle"), raw, shape, truth)

    control_refit(prepared_path, raw_path, decomposed_dir / "eval_control.pickle")
    report("control (no neighbours)", load(decomposed_dir / "eval_control.pickle"), raw, shape, truth)


def run_synthetic_eval(workdir: Path) -> None:
    from gausspyplus.decomposition.decompose import GaussPyDecompose

    print("\n=== Synthetic 9x9 field (perturbations in the spectra) ===\n")
    for sub in ["gpy_prepared", "gpy_decomposed"]:
        (workdir / sub).mkdir(parents=True, exist_ok=True)
    prepared, true_mean, isolated = build_synthetic_field()
    prepared_path = workdir / "gpy_prepared" / "synthetic.pickle"
    with open(prepared_path, "wb") as f:
        pickle.dump(prepared, f, protocol=2)

    decompose = GaussPyDecompose()
    decompose.path_to_pickle_file = prepared_path
    decompose.alpha1, decompose.alpha2 = 2.58, 5.14
    decompose.suffix = "_g+"
    decompose.improve_fitting = True
    decompose.use_ncpus, decompose.log_output, decompose.verbose = 1, False, False
    decompose.decompose()

    run_arms(
        prepared_path,
        workdir / "gpy_decomposed" / "synthetic_g+_fit_fin.pickle",
        (9, 9),
        truth=(true_mean, isolated, prepared["location"]),
    )
    print(f"\nisolated feature (channel {ISOLATED_MEAN}) injected at {isolated}")


def run_grs_eval(workdir: Path) -> None:
    from gausspyplus.decomposition.decompose import GaussPyDecompose
    from gausspyplus.preparation.prepare import GaussPyPrepare

    print("\n=== 5x5 GRS test field ===\n")
    prepare = GaussPyPrepare()
    prepare.path_to_file = ROOT / "data" / "grs-test_field_5x5.fits"
    prepare.dirpath_gpy = workdir
    prepare.use_ncpus, prepare.log_output, prepare.verbose = 1, False, False
    prepare.prepare_cube()
    prepared_path = workdir / "gpy_prepared" / "grs-test_field_5x5.pickle"

    decompose = GaussPyDecompose()
    decompose.path_to_pickle_file = prepared_path
    decompose.alpha1, decompose.alpha2 = 2.58, 5.14
    decompose.suffix = "_g+"
    decompose.improve_fitting = True
    decompose.use_ncpus, decompose.log_output, decompose.verbose = 1, False, False
    decompose.decompose()

    run_arms(prepared_path, workdir / "gpy_decomposed" / "grs-test_field_5x5_g+_fit_fin.pickle", (5, 5))


if __name__ == "__main__":
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="gdcluster_eval_"))
    print(f"outputs in {base}")
    run_synthetic_eval(base / "synthetic")
    run_grs_eval(base / "grs")
