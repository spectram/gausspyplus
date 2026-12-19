"""Before/after figure for issue #18 on a synthetic cube with a descending velocity axis.

Usage (repo root): poetry run python issue18_figure.py <work_dir> <out.png>
"Before" is finalize.py at 38af866^, read from git; "after" is the working tree.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from gausspyplus.decomposition.decompose import GaussPyDecompose
from gausspyplus.preparation.prepare import GaussPyPrepare
from gausspyplus.processing import finalize as new


def make_cube(path):
    """5x5 pixels, one Gaussian each, velocity axis running from +60 down to -59.5 km/s."""
    rng = np.random.default_rng(18)
    velocity = 60.0 - 0.5 * np.arange(240)
    amp = rng.uniform(1.5, 3.0, (5, 5))
    mean = rng.uniform(-8.0, 8.0, (5, 5))
    sigma = np.linspace(1.5, 6.0, 25).reshape(5, 5)
    data = amp * np.exp(-0.5 * ((velocity[:, None, None] - mean) / sigma) ** 2)
    data += rng.normal(0, 0.1, data.shape)
    header = fits.Header()
    axes = [("GLON-CAR", "deg", 30.0, -0.006), ("GLAT-CAR", "deg", 0.0, 0.006), ("VELO-LSR", "km/s", 60.0, -0.5)]
    for i, (ctype, cunit, crval, cdelt) in enumerate(axes, start=1):
        header[f"CTYPE{i}"], header[f"CUNIT{i}"] = ctype, cunit
        header[f"CRVAL{i}"], header[f"CDELT{i}"], header[f"CRPIX{i}"] = crval, cdelt, 1.0
    header["BUNIT"] = "K"
    fits.writeto(path, data.astype("float32"), header, overwrite=True)
    return velocity, data, sigma, np.sqrt(2 * np.pi) * amp * sigma


def main(work, out):
    work.mkdir(parents=True, exist_ok=True)
    velocity, data, sigma, int_tot = make_cube(work / "synthetic.fits")

    prepare = GaussPyPrepare()
    prepare.path_to_file, prepare.dirpath_gpy = work / "synthetic.fits", work
    prepare.use_ncpus, prepare.log_output, prepare.verbose = 1, False, False
    prepare.prepare_cube()
    decompose = GaussPyDecompose()
    decompose.path_to_pickle_file = work / "gpy_prepared" / "synthetic.pickle"
    decompose.alpha1, decompose.alpha2, decompose.suffix, decompose.improve_fitting = 2.58, 5.14, "_g+", True
    decompose.use_ncpus, decompose.log_output, decompose.verbose = 1, False, False
    decompose.decompose()

    source = subprocess.check_output(["git", "show", "38af866^:gausspyplus/processing/finalize.py"])
    (work / "finalize_old.py").write_bytes(source)
    spec = importlib.util.spec_from_file_location("finalize_old", work / "finalize_old.py")
    old = importlib.util.module_from_spec(spec)
    sys.modules["finalize_old"] = old
    spec.loader.exec_module(old)

    tables = {}
    for label, module in (("before", old), ("after", new)):
        f = module.Finalize(
            path_to_pickle_file=decompose.path_to_pickle_file,
            path_to_decomp_file=work / "gpy_decomposed" / "synthetic_g+_fit_fin.pickle",
        )
        f.use_ncpus = 1
        f.finalize_dct()
        tables[label] = f.make_table(save=False)

    plt.rcParams.update({"font.size": 15, "axes.labelsize": 17, "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    axes[0].step(velocity, data[:, 2, 2], where="mid", color="0.2", alpha=0.8)
    axes[0].set(xlabel=r"$v$ [km s$^{-1}$]", ylabel=r"$T$ [K]", xlim=(-35, 35))
    axes[0].text(0.05, 0.92, "(a) pixel (2, 2)\n" + r"CDELT3 $<0$", va="top", transform=axes[0].transAxes)

    panels = [("vel_disp", sigma, r"$\sigma_v$ [km s$^{-1}$]", "(b)"), ("int_tot", int_tot, r"$W$ [K km s$^{-1}$]", "(c)")]
    for ax, (column, truth, name, tag) in zip(axes[1:], panels):
        for label, color, marker in (("before", "#d95f02", "v"), ("after", "#1b9e77", "o")):
            t = tables[label]
            true_values = truth[np.asarray(t["y_pos"]), np.asarray(t["x_pos"])]
            ax.scatter(true_values, t[column], c=color, marker=marker, s=50, alpha=0.7, label=label)
            print(label, column, f"n={len(t)} min={t[column].min():.2f} max={t[column].max():.2f}")
        line = np.array([0, truth.max() * 1.05])
        ax.plot(line, line, color="0.3", alpha=0.6, label="1:1")
        ax.plot(line, -line, color="0.3", ls=":", alpha=0.6, label=r"1:$-$1")
        ax.axhline(0, color="0.6", lw=0.8, alpha=0.6)
        ax.set(xlabel=f"true {name}", ylabel=f"table {name}")
        ax.text(0.05, 0.92, f"{tag} {column}", va="top", transform=ax.transAxes)
    axes[1].legend(loc="lower left", fontsize=13)
    for ax in axes:
        ax.minorticks_on()
        ax.tick_params(which="major", direction="in", top=True, right=True, length=7, width=1.3)
        ax.tick_params(which="minor", direction="in", top=True, right=True, length=4, width=1)
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
