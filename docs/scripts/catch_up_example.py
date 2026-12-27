"""Worked example for docs/CATCH_UP_GUIDE.md: run the pipeline on the GRS test field and draw the figures.

Run it in the environment of the repository, from anywhere:

    poetry run python docs/scripts/catch_up_example.py            # 30 x 30 pixel cutout, about a minute or two
    poetry run python docs/scripts/catch_up_example.py --full     # whole 60 x 70 pixel test field
    poetry run python docs/scripts/catch_up_example.py --train    # also train alpha1 and alpha2 (minutes)

Pipeline products go to a folder in the system's temporary directory (--output), figures and the numbers quoted in
the guide (summary.json) to docs/images/catch_up_guide (--figures). Nothing in the package is changed.
"""

import argparse
import contextlib
import json
import os
import pickle
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import AutoMinorLocator

from gausspyplus.decomposition.agd_decomposer import AGD, _initial_guess
from gausspyplus.decomposition.decompose import GaussPyDecompose
from gausspyplus.decomposition.gaussian_functions import multi_component_gaussian_model
from gausspyplus.preparation.prepare import GaussPyPrepare
from gausspyplus.processing.component_arrays import components_to_arrays
from gausspyplus.processing.finalize import Finalize
from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting
from gausspyplus.training.training import GaussPyTraining
from gausspyplus.training.training_set import GaussPyTrainingSet

REPO = Path(__file__).resolve().parents[2]
CUBE = REPO / "data" / "grs-test_field.fits"
SMALL_CUBE = REPO / "data" / "grs-test_field_10x10.fits"
CUTOUT = (slice(15, 45), slice(20, 50))  # (y, x) of the default 30 x 30 pixel cutout
ALPHA1, ALPHA2 = 2.58, 5.14  # the values the GRS tutorial obtains by training on this field

#  Settings of the GRS tutorial (tutorials/step_5 and step_6); everything else keeps the package default.
PHASE_1 = dict(refit_residual=False, mean_separation=2.0)
PHASE_2 = dict(refit_residual=False, mean_separation=4.0, min_weight=0.6)
PHASE_3 = dict(gdcluster_neighbor_radius=4.2)  # twice the 46" beam, in 22" pixels

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update(
    {
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 13,
        "axes.labelsize": 15,
        "legend.fontsize": 12,
        "svg.fonttype": "none",
        "savefig.dpi": 160,
    }
)


@contextlib.contextmanager
def quiet(path):
    """Send the long printed output of a stage to a file."""
    with open(path, "a") as file, contextlib.redirect_stdout(file), contextlib.redirect_stderr(file):
        yield


def load(path):
    with open(path, "rb") as file:
        return pickle.load(file)


def configure(stage, ncpus, **settings):
    for key, value in {"use_ncpus": ncpus, **settings}.items():
        setattr(stage, key, value)
    return stage


class Pipeline:
    """The stages in order; each method returns the path of the pickle it wrote."""

    def __init__(self, cube, output, ncpus, reuse=False):
        self.reuse = reuse
        self.cube, self.output, self.ncpus = Path(cube), Path(output), ncpus
        self.output.mkdir(parents=True, exist_ok=True)
        os.chdir(self.output)  # the decomposition writes a temporary file into the working directory
        self.log = self.output / "printed_output.txt"
        self.seconds = {}

    def _run(self, name, function, product=None):
        if self.reuse and product is not None and product.exists():
            return None
        start = time.time()
        with quiet(self.log):
            result = function()
        self.seconds[name] = round(time.time() - start, 1)
        return result

    def train(self):
        training_set = configure(
            GaussPyTrainingSet(), self.ncpus, path_to_file=self.cube, dirpath_gpy=self.output,
            filename_out="training_set.pickle", n_spectra=100, rchi2_limit=1.2, max_fwhm=50.0,
        )  # fmt: skip
        self._run("training set", training_set.decompose_spectra)
        training = configure(
            GaussPyTraining(), self.ncpus, dirpath_gpy=self.output, alpha1_initial=2.0, alpha2_initial=6.0,
            path_to_training_set=self.output / "gpy_training" / "training_set.pickle",
        )  # fmt: skip
        return self._run("training", training.training)

    def prepare(self, **settings):
        stage = configure(GaussPyPrepare(path_to_file=self.cube, gpy_dirname=self.output), self.ncpus, **settings)
        product = self.output / "gpy_prepared" / f"{self.cube.stem}.pickle"
        self._run("prepare", stage.prepare_cube, product)
        return product

    def decompose(self, prepared, alphas, suffix="_g+", **settings):
        stage = configure(GaussPyDecompose(path_to_pickle_file=prepared), self.ncpus, suffix=suffix, **settings)
        stage.alpha1, stage.alpha2 = alphas
        product = self.output / "gpy_decomposed" / f"{self.cube.stem}{suffix}_fit_fin.pickle"
        self._run(f"decompose{suffix}", stage.decompose, product)
        return product

    def refit(self, prepared, decomposed, phase, **settings):
        stage = configure(
            SpatialFitting(path_to_pickle_file=prepared, path_to_decomp_file=decomposed), self.ncpus, **settings
        )
        run = stage.spatial_fitting_gdcluster if phase == 3 else lambda: stage.spatial_fitting(continuity=phase == 2)
        stem = decomposed.stem.replace("_sf-p1", "").replace("_sf-p2", "")  # the package's naming rule
        product = decomposed.with_name(f"{stem}_sf-p{phase}.pickle")
        self._run(f"phase {phase}", run, product)
        return product

    def finalize(self, prepared, decomposed):
        stage = configure(Finalize(path_to_pickle_file=prepared, path_to_decomp_file=decomposed), self.ncpus)
        stage.dct_params = {"refit_residual": False, "mean_separation": 4.0, "_w_start": 2 / 3}

        def run():
            stage.finalize_dct()
            return stage.make_table()

        return self._run("finalize", run)


def statistics(prepared, decomposed):
    """Summary numbers of one decomposition, with the flags counted the way the spatial refitting counts them."""
    fit = load(decomposed)
    n = np.array([value or 0 for value in fit["N_components"]])
    fitted = n > 0
    header = load(prepared)["header"]
    n_map = n.reshape(header["NAXIS2"], header["NAXIS1"])
    steps = np.concatenate([np.abs(np.diff(n_map, axis=0)).ravel(), np.abs(np.diff(n_map, axis=1)).ravel()])
    sp = SpatialFitting(path_to_pickle_file=prepared, path_to_decomp_file=decomposed)
    sp.log_output, sp.phase_two = False, False
    sp._check_settings()
    sp._initialize()
    sp.determine_spectra_for_flagging()
    return {
        "spectra": int(n.size),
        "components": int(n.sum()),
        "spectra without a component": int((~fitted).sum()),
        "mean step in N between adjacent pixels": round(float(steps.mean()), 3),
        "mean rchi2 of fitted spectra": round(
            float(np.mean(np.array(fit["best_fit_rchi2"])[fitted].astype(float))), 3
        ),
        "flag blended": int(sp.mask_blended.sum()),
        "flag negative residual": int(sp.mask_neg_res_peak.sum()),
        "flag broad": int(sp.mask_broad_flagged.sum()),
        "flag residual not normal": int(sp.mask_residual.sum()),
        "flag number of components": int(sp.mask_ncomps.sum()),
    }


def style(ax, minor=True):
    if minor:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="major", direction="in", top=True, right=True, length=7, width=1.1)
    ax.tick_params(which="minor", direction="in", top=True, right=True, length=4, width=0.9)


def count(n):
    return f"{n} component" if n == 1 else f"{n} components"


def tag(ax, text, x=0.012, y=0.93, ha="left"):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va="top", color=INK, fontsize=13,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=2))  # fmt: skip


def save(fig, figures, name):
    for suffix in ["png", "svg"]:
        fig.savefig(figures / f"{name}.{suffix}", bbox_inches="tight", facecolor="white",
                    metadata={"Date": None} if suffix == "svg" else None)  # fmt: skip
    plt.close(fig)


def draw_fit(ax, x, data, fit, i):
    amps, fwhms, means = (fit[key][i] or [] for key in ["amplitudes_fit", "fwhms_fit", "means_fit"])
    ax.step(x, data, where="mid", color=GREY, lw=1, alpha=0.8)
    for amp, fwhm, mean in zip(amps, fwhms, means):
        ax.plot(x, multi_component_gaussian_model([amp], [fwhm], [mean], x), color=BLUE, lw=1.6, alpha=0.8)
    ax.plot(x, multi_component_gaussian_model(amps, fwhms, means, x), color=ORANGE, lw=2, alpha=0.8)


def window(prepared, i, margin=25):
    """Channel range around the signal intervals of spectrum i."""
    intervals = prepared["signal_ranges"][i]
    return max(0, intervals[0][0] - margin), min(len(prepared["x_values"]) - 1, intervals[-1][1] + margin)


def figure_one_spectrum(figures, prepared, plain, improved, alphas):
    """What prepare and decompose do to one spectrum: the one where the improved fitting lowers the AICc most."""
    aicc_plain = [
        #  the plain AGD run stores no AICc: compute it with the same function the package uses
        _aicc(prepared, plain, i)
        for i in range(len(prepared["data_list"]))
    ]
    gain = np.array(aicc_plain) - np.array(
        [value if value is not None else np.nan for value in improved["best_fit_aicc"]]
    )
    changed = np.array(improved["N_components"]) > np.array(plain["N_components"])
    i = int(np.nanargmax(np.where(changed, gain, np.nan)))

    x, data, rms = prepared["x_values"], prepared["data_list"][i], prepared["error"][i][0]
    errors = np.full(x.size, rms)
    guess = _initial_guess(x, data, errors=rms, alpha=alphas[0], SNR_thresh=3.0, SNR2_thresh=3.0)
    initial = AGD(x, data, errors, alpha1=alphas[0], alpha2=alphas[1], SNR_thresh=3.0, SNR2_thresh=3.0,
                  perform_final_fit=False, phase="two")["initial_parameters"]  # fmt: skip
    _, _, initial_means = np.split(np.array(initial), 3)

    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True, gridspec_kw={"hspace": 0})
    axes[0].step(x, data, where="mid", color=GREY, lw=1)
    for low, upp in prepared["signal_ranges"][i]:
        axes[0].axvspan(low, upp, color=BLUE, alpha=0.12, lw=0)
    axes[0].axhline(3 * rms, color=ORANGE, ls="--", lw=1.5, alpha=0.8)
    axes[0].axhspan(-rms, rms, color=ORANGE, alpha=0.2, lw=0)
    tag(axes[0], r"(a) prepare: signal range (blue), $\pm\sigma_{\rm rms}$ (band), $3\,\sigma_{\rm rms}$ (dashed)")
    axes[1].plot(x, guess["u2"] * 1e3, color=INK, lw=1.4)
    axes[1].axhline(guess["thresh2"] * 1e3, color=ORANGE, ls="--", lw=1.5, alpha=0.8)
    for mean in initial_means:
        axes[1].axvline(mean, color=BLUE, lw=1.4, alpha=0.7)
    tag(axes[1], rf"(b) decompose: smoothed second derivative ($\alpha_1={alphas[0]}$), its threshold (dashed),"
                 "\n" rf"      first guesses from $\alpha_1$ and $\alpha_2$ (blue lines)")  # fmt: skip
    axes[1].set_ylim(1.7 * guess["u2"].min() * 1e3, 2.2 * guess["u2"].max() * 1e3)
    for ax, fit, text in [(axes[2], plain, "(c) AGD fit only"), (axes[3], improved, "(d) after the improved fitting")]:
        draw_fit(ax, x, data, fit, i)
        ax.axhline(0, color=GREY, lw=0.6)
        tag(ax, f"{text}: {count(fit['N_components'][i])}")
    for ax in axes:
        style(ax)
    for ax in axes[[0, 2, 3]]:
        ax.set_ylim(-4 * rms, 1.45 * data.max())
        ax.set_ylabel(r"$T$ [K]")
    axes[1].set_ylabel(r"d$^2T$/d$v^2$ [mK chan$^{-2}$]")
    axes[-1].set_xlabel("channel")
    axes[-1].set_xlim(*window(prepared, i))
    fig.align_ylabels()
    save(fig, figures, "one_spectrum")
    return {
        "pixel (y, x) in cutout": [int(v) for v in prepared["location"][i]],
        "components AGD only": int(plain["N_components"][i]),
        "components improved": int(improved["N_components"][i]),
        "rms": round(float(rms), 3),
    }


def _aicc(prepared, fit, i):
    from gausspyplus.definitions.model import Model
    from gausspyplus.definitions.spectrum import Spectrum

    if not fit["N_components"][i]:
        return np.nan
    model = Model(
        spectrum=Spectrum(
            prepared["data_list"][i], prepared["x_values"], prepared["error"][i][0],
            prepared["signal_ranges"][i], prepared["noise_spike_ranges"][i],
        )
    )  # fmt: skip
    model.parameters = fit["amplitudes_fit"][i] + fit["fwhms_fit"][i] + fit["means_fit"][i]
    return model.aicc


def figure_maps(figures, prepared_path, paths):
    counts = {name: components_to_arrays(path, prepared_path)["n_components"] for name, path in paths.items()}
    vmax = 6
    ramp = plt.get_cmap("Blues")(np.linspace(0.0, 1.0, vmax + 1))
    cmap = ListedColormap(ramp)
    norm = BoundaryNorm(np.arange(-0.5, vmax + 1.5), cmap.N)
    fig, axes = plt.subplots(1, len(counts), figsize=(4 * len(counts), 4.3), sharey=True, gridspec_kw={"wspace": 0})
    for ax, letter, (name, n) in zip(axes, "abcd", counts.items()):
        image = ax.imshow(n, origin="lower", cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
        style(ax)
        ax.tick_params(which="both", color=INK)
        tag(ax, f"({letter}) {name}: $N$ = {n.sum()}", x=0.03, y=0.97)
        ax.set_xlabel(r"$x$ [pixel]")
    axes[0].set_ylabel(r"$y$ [pixel]")
    fig.colorbar(image, ax=axes, ticks=range(vmax + 1), label=r"$N_{\rm comp}$", pad=0.01, extend="max")
    save(fig, figures, "component_maps")


def _isolated(fit_before, fit_after, shape):
    """Index of the changed spectrum whose component number moved most towards the median of its neighbours."""
    before, after = (np.array([n or 0 for n in fit["N_components"]]).reshape(shape) for fit in [fit_before, fit_after])
    best, best_gain = None, -np.inf
    for y in range(1, shape[0] - 1):
        for x in range(1, shape[1] - 1):
            if before[y, x] == after[y, x]:
                continue
            box = after[y - 1 : y + 2, x - 1 : x + 2]
            median = np.median(np.delete(box.ravel(), 4))
            gain = abs(before[y, x] - median) - abs(after[y, x] - median)
            if gain > best_gain:
                best, best_gain, best_median = (y, x), gain, median
    return best, best_median


def figure_refits(figures, prepared, fits_by_stage, shape):
    pairs = [("decompose", "phase 1"), ("phase 1", "phase 2")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharey="row", gridspec_kw={"wspace": 0, "hspace": 0.28})
    chosen = {}
    for row, letters, (old, new) in zip(axes, ["ab", "cd"], pairs):
        (y, x), median = _isolated(fits_by_stage[old], fits_by_stage[new], shape)
        i = [tuple(loc) for loc in prepared["location"]].index((y, x))
        for ax, letter, name in zip(row, letters, [old, new]):
            draw_fit(ax, prepared["x_values"], prepared["data_list"][i], fits_by_stage[name], i)
            tag(ax, f"({letter}) pixel ({y}, {x}) after {name}: {count(fits_by_stage[name]['N_components'][i])}")
            style(ax)
            low, upp = window(prepared, i)
            ax.set_xlim(low, upp)
            ax.set_ylim(top=1.3 * prepared["data_list"][i].max())
        row[0].set_ylabel(r"$T$ [K]")
        chosen[new] = {
            "pixel (y, x) in cutout": [y, x],
            "before": int(fits_by_stage[old]["N_components"][i]),
            "after": int(fits_by_stage[new]["N_components"][i]),
            "median of the 8 neighbours": float(median),
        }
    for ax in axes[-1]:
        ax.set_xlabel("channel")
    save(fig, figures, "refit_examples")
    return chosen


#  One setting changed at a time: (label, settings of prepare and decompose, settings of phases 1 and 2).
VARIATIONS = [
    ("defaults", {}, {}),
    (r"snr = 5", {"snr": 5.0}, {"snr": 5.0}),
    (r"snr = 2", {"snr": 2.0}, {"snr": 2.0}),
    (r"significance = 10", {"significance": 10.0}, {"significance": 10.0}),
    (r"significance = 3", {"significance": 3.0}, {"significance": 3.0}),
    (r"alpha1, alpha2 doubled", {"alphas": (2 * ALPHA1, 2 * ALPHA2)}, {}),
    (r"improve_fitting = False", {"improve_fitting": False}, None),
    (r"refit_broad, refit_blended = False", {"refit_broad": False, "refit_blended": False},
     {"refit_broad": False, "refit_blended": False, "flag_broad": False, "flag_blended": False}),
    (r"min_fwhm = 5", {"min_fwhm": 5.0}, {}),
    (r"max_ncomps = 2", {"max_ncomps": 2}, {}),
]  # fmt: skip


def _run_variation(job):
    (label, first, spatial), folder, ncpus = job
    run = Pipeline(SMALL_CUBE, folder, ncpus)
    first = dict(first)
    alphas = first.pop("alphas", (ALPHA1, ALPHA2))
    prepared = run.prepare(**{k: v for k, v in first.items() if k in ["snr", "significance"]})
    decomposed = run.decompose(prepared, alphas, **first)
    row = {"setting": label, "decompose": int(sum(n or 0 for n in load(decomposed)["N_components"]))}
    if spatial is not None:
        phase_1 = run.refit(prepared, decomposed, 1, **{**PHASE_1, **spatial})
        phase_2 = run.refit(prepared, phase_1, 2, **{**PHASE_2, **spatial})
        row["phase 2"] = int(sum(n or 0 for n in load(phase_2)["N_components"]))
    return row


def parameter_study(output, ncpus):
    """Total number of components on the 10 x 10 field, one setting changed at a time, two CPUs per setting."""
    jobs = [(variation, output / f"variation_{i}", min(2, ncpus)) for i, variation in enumerate(VARIATIONS)]
    #  Every job works in its own directory and process, so the jobs cannot disturb each other.
    with ProcessPoolExecutor(max_workers=max(1, ncpus // 2)) as pool:
        return list(pool.map(_run_variation, jobs))


def figure_parameters(figures, rows):
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(rows))[::-1]
    for key, color, marker, offset in [("decompose", BLUE, "o", 0.13), ("phase 2", ORANGE, "s", -0.13)]:
        ax.plot([row.get(key, np.nan) for row in rows], y + offset, marker, color=color, ms=9, alpha=0.85,
                label=f"after {key}")  # fmt: skip
        ax.axvline(rows[0][key], color=color, lw=1.2, ls=":", alpha=0.8)
    ax.set_yticks(y, [row["setting"] for row in rows])
    ax.set_xlabel(r"total number of components in 100 spectra")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    style(ax, minor=False)
    ax.legend(frameon=False, loc="lower right")
    save(fig, figures, "parameter_effects")


def write_cutout(output):
    data, header = fits.getdata(CUBE, header=True)
    y, x = CUTOUT
    header["CRPIX1"] -= x.start
    header["CRPIX2"] -= y.start
    path = output / "grs_cutout.fits"
    fits.writeto(path, data[:, y, x], header, overwrite=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="use the whole test field instead of the cutout")
    parser.add_argument("--train", action="store_true", help="train alpha1 and alpha2 instead of using known values")
    parser.add_argument("--reuse", action="store_true", help="keep products of the main run that already exist")
    parser.add_argument("--ncpus", type=int, default=max(1, int(0.75 * os.cpu_count())))
    parser.add_argument("--output", type=Path, default=Path(tempfile.gettempdir()) / "gausspyplus_catch_up")
    parser.add_argument("--figures", type=Path, default=REPO / "docs" / "images" / "catch_up_guide")
    args = parser.parse_args()
    output, figures = args.output.resolve(), args.figures.resolve()
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    run = Pipeline(CUBE if args.full else write_cutout(output), output / "example", args.ncpus, args.reuse)
    alphas = tuple(float(alpha) for alpha in run.train()) if args.train else (ALPHA1, ALPHA2)
    prepared = run.prepare()
    plain = run.decompose(prepared, alphas, suffix="_agd", improve_fitting=False)
    paths = {"decompose": run.decompose(prepared, alphas)}
    paths["phase 1"] = run.refit(prepared, paths["decompose"], 1, **PHASE_1)
    paths["phase 2"] = run.refit(prepared, paths["phase 1"], 2, **PHASE_2)
    paths["phase 3"] = run.refit(prepared, paths["phase 2"], 3, **PHASE_3)
    table = run.finalize(prepared, paths["phase 2"])

    data = load(prepared)
    shape = (data["header"]["NAXIS2"], data["header"]["NAXIS1"])
    summary = {"field": "full" if args.full else "30 x 30 cutout", "alphas": alphas, "ncpus": args.ncpus}
    summary["stages"] = {name: statistics(prepared, path) for name, path in paths.items()}
    n_plain = load(plain)["N_components"]
    summary["components AGD only"] = int(sum(n or 0 for n in n_plain))
    summary["rows in final table"] = len(table)
    summary["one spectrum"] = figure_one_spectrum(figures, data, load(plain), load(paths["decompose"]), alphas)
    figure_maps(figures, prepared, paths)
    summary["refit examples"] = figure_refits(figures, data, {name: load(path) for name, path in paths.items()}, shape)
    summary["parameter study"] = parameter_study(output, args.ncpus)
    figure_parameters(figures, summary["parameter study"])
    summary["seconds"] = run.seconds
    (figures / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
