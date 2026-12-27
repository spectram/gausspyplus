"""Draw the simple and the detailed diagram of the pipeline stages for docs/CATCH_UP_GUIDE.md (SVG and PNG).

poetry run python docs/scripts/catch_up_diagrams.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIGURES = Path(__file__).resolve().parents[2] / "docs" / "images" / "catch_up_guide"
INK, GREY, BLUE, ORANGE, AQUA = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "svg.fonttype": "none"})


def canvas():
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 160), ylim=(0, 90))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, color, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", facecolor="white",
                                edgecolor=color, lw=2.2, ls="--" if dashed else "-"))  # fmt: skip


def arrow(ax, start, end, color=INK, dashed=False, bend=0.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=20, lw=1.8, color=color, shrinkA=0,
                                 shrinkB=0, ls="--" if dashed else "-", connectionstyle=f"arc3,rad={bend}"))  # fmt: skip


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.svg", facecolor="white", metadata={"Date": None})
    fig.savefig(FIGURES / f"{name}.png", facecolor="white", dpi=120)
    plt.close(fig)


def simple():
    fig, ax = canvas()
    boxes = [
        (6, 52, "Train", "how much to smooth\nbefore looking for peaks", BLUE),
        (59, 52, "Prepare", "noise and signal ranges\nof every spectrum", BLUE),
        (112, 52, "Decompose", "fit each spectrum\non its own", BLUE),
        (112, 14, "Refit, phase 1", "repair flagged fits with\nneighbours' solutions", ORANGE),
        (59, 14, "Refit, phase 2", "make centroids agree\nwith the neighbours", ORANGE),
        (6, 14, "Finalize", "table, maps and\nmodel cube in km/s", AQUA),
    ]
    for x, y, title, text, color in boxes:
        box(ax, x, y, 42, 25, color)
        ax.text(x + 21, y + 18, title, ha="center", va="center", fontsize=25, color=INK, weight="bold")
        ax.text(x + 21, y + 8.5, text, ha="center", va="center", fontsize=18, color=INK, linespacing=1.35)
    for start, end in [((48.5, 64), (58.5, 64)), ((101.5, 64), (111.5, 64)), ((133, 51.5), (133, 39.5)),
                       ((111.5, 26), (101.5, 26)), ((58.5, 26), (48.5, 26))]:  # fmt: skip
        arrow(ax, start, end)
    save(fig, "phases_simple")


DETAILED = [
    # x, y, w, h, colour, dashed, title, class, lines, output
    (2, 47, 37, 41, BLUE, False, "1  Training set + training", "GaussPyTrainingSet, GaussPyTraining",
     ["fit random spectra from their local maxima,", "keep those with rchi2 < rchi2_limit",
      "gradient descent on alpha1, alpha2 until the", "first guesses best recover those fits (F1)", "",
      "rchi2_limit 1.5, n_spectra 100", "order 6, two_phase_decomposition True"],
     "gpy_training/*.pickle, alpha1, alpha2"),
    (42, 47, 37, 41, BLUE, False, "2  Prepare", "GaussPyPrepare.prepare_cube",
     ["noise from channels left after masking", "long same-sign runs and high peaks",
      "signal ranges: peak > snr, area > significance,", "padded until they hold min_channels",
      "negative spikes < -snr_noise_spike rms cut", "", "snr 3, significance 5", "pad_channels 5, min_channels 100"],
     "gpy_prepared/<cube>.pickle"),
    (82, 47, 37, 41, BLUE, False, "3a  Decompose: AGD", "agd_decomposer.AGD",
     ["smooth with alpha1, find curvature minima:", "first guesses for narrow components",
      "subtract them, repeat on the residual with", "alpha2 for the broad components",
      "least-squares fit of all guesses (lmfit)", "", "alpha1, alpha2: required, no default",
      "snr_thresh, snr2_thresh = snr"],
     "initial guesses and first fit, in memory"),
    (122, 47, 36, 41, BLUE, False, "3b  Decompose: improve", "gp_plus.try_to_improve_fitting",
     ["drop components below snr_fit, significance", "or min_fwhm, then refit",
      "add components at positive residual peaks", "replace those that cause negative residuals,",
      "are too broad, or are blended", "keep a change only if the AICc drops", "",
      "snr_fit = snr / 2, min_fwhm 1", "fwhm_factor 2, min_pvalue 0.01"],
     "gpy_decomposed/*_fit_fin.pickle"),
    (122, 3, 36, 37, ORANGE, False, "4  Refit, phase 1", "SpatialFitting.spatial_fitting()",
     ["flag: blended, negative residual, broad,", "residual not normal, N unlike neighbours",
      "refit from one neighbour, then from the", "grouped average of all neighbours",
      "accept if the flag total does not rise and", "AICc drops or the residual is normal", "",
      "mean_separation 2, fwhm_separation 4"],
     "*_sf-p1.pickle"),
    (82, 3, 37, 37, ORANGE, False, "5  Refit, phase 2", "SpatialFitting.spatial_fitting(continuity=True)",
     ["check every spectrum in 4 directions, 2 pixels", "out: which centroids do neighbours share?",
      "refit where the number of centroids in such", "an interval is wrong",
      "loosen the required weight step by step", "", "min_weight 0.5, weight_factor 2"],
     "*_sf-p2.pickle"),
    (42, 3, 37, 37, ORANGE, True, "6  Refit, phase 3 (optional)", "SpatialFitting.spatial_fitting_gdcluster()",
     ["match components with all neighbours inside", "a radius; drop what few share, add what many",
      "share, refit within the neighbours' range", "no AICc test: can make fits worse", "",
      "refit_gdcluster False, gdcluster_min_comp 6", "gdcluster_neighbor_radius: required"],
     "*_sf-p3.pickle"),
    (2, 3, 37, 37, AQUA, False, "7  Finalize", "Finalize",
     ["channels to km/s, one table row per", "component, with its quality flags",
      "maps of noise, rchi2 and N; model cube", "", "dct_params: use the phase 2 settings",
      "main_beam_efficiency: a fraction, not percent"],
     "*_finalized.dat, gpy_maps/*.fits"),
]  # fmt: skip


def detailed():
    fig, ax = canvas()
    for x, y, w, h, color, dashed, title, cls, lines, output in DETAILED:
        box(ax, x, y, w, h, color, dashed)
        ax.text(x + 1.5, y + h - 3, title, va="center", fontsize=15.5, color=INK, weight="bold")
        ax.text(x + 1.5, y + h - 6.6, cls, va="center", fontsize=10.8, color=GREY)
        for i, line in enumerate(lines):
            ax.text(x + 1.5, y + h - 10.6 - 2.9 * i, line, va="center", fontsize=11.6, color=INK)
        ax.text(x + 1.5, y + 2.2, output, va="center", fontsize=11.2, color=INK, style="italic")
        ax.plot([x + 1.5, x + w - 1.5], [y + 4.2, y + 4.2], color=color, lw=0.8, alpha=0.6)
    for start, end in [((39.2, 67), (41.8, 67)), ((79.2, 67), (81.8, 67)), ((119.2, 67), (121.8, 67)),
                       ((140, 46.8), (140, 40.3)), ((121.8, 21), (119.2, 21))]:  # fmt: skip
        arrow(ax, start, end)
    arrow(ax, (81.8, 21), (79.2, 21), dashed=True)
    arrow(ax, (41.8, 21), (39.2, 21), dashed=True)
    #  phase 3 is optional: phase 2 also goes straight to finalize
    ax.plot([100, 100], [40.2, 43.5], color=INK, lw=1.8)
    ax.plot([100, 20], [43.5, 43.5], color=INK, lw=1.8)
    arrow(ax, (20, 43.5), (20, 40.3))
    ax.text(60, 45, "without phase 3", ha="center", va="center", fontsize=11.2, color=GREY)
    save(fig, "phases_detailed")


if __name__ == "__main__":
    simple()
    detailed()
