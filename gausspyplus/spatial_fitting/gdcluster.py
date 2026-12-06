"""Phase 3 spatially coherent refitting: GDCluster-style consensus refinement.

Implements the fit-refinement method of Liu & Du 2025 (GDCluster; ApJ 994, 76,
doi:10.3847/1538-4357/ae0b5f; preprint arXiv:2509.16572), Sect. 2.2,
as an opt-in third phase of gausspyplus's spatially coherent refitting, complementary to phases
1/2 (Riener+2019, implemented in ``spatial_fitting.py``). Phases 1/2 are flag-triggered:
whole-solution swaps are only accepted if they improve AICc/quality flags. This phase is
consensus-driven and per-component: it is applied unconditionally to every sightline. Each
fitted Gaussian component is matched against its spatial neighbors' components (Eq. 13-14 of
the paper), components without enough neighbor support are dropped, components the neighbors
agree exist but are missing centrally are added, and the (possibly adjusted) component set is
refit once with parameter bounds taken from the matched neighbors (deviation 10) -- the new fit
is always accepted (no AICc gate).

Running it: set ``refit_gdcluster = True`` (default False) and phase 3 runs automatically after phase 2
(``SpatialFitting.spatial_fitting(continuity=True)``), on phase 2's output, writing ``..._sf-p3``. Or call
``SpatialFitting.spatial_fitting_gdcluster()`` on any decomposition pickle; that runs whatever the switch says
(with a warning if it is False).

The paper's hyperparameters and their GaussPy+ counterparts:

- ``r_v_diff`` (Table 1: 1.22) -> ``gdcluster_r_vdiff``.
- ``min_comp`` (Table 1: 6) -> ``gdcluster_min_comp`` (see deviation 11 and ``gdcluster_min_comp_fraction``).
- neighbourhood radius ("twice the angular resolution") -> ``gdcluster_neighbor_radius``, in pixels, required.
- ``sigma_min`` (Table 1: 1.5 km/s for HI, "the spectrum resolution" by default) corresponds to GaussPy+'s
  ``min_fwhm`` (in channels and as a FWHM, not a sigma), which the quality control applies to every fit.
- ``SNR_0``, ``SNR_2``, ``SNR_4`` set the thresholds of GDCluster's own derivative spectroscopy (Sect. 2.1).
  Phase 3 starts from GaussPy+'s fits instead (deviation 1), so they have no counterpart here; GaussPy+'s own
  ``snr``, ``snr_fit`` and ``significance`` apply through its quality control.

Phase 3 is meant to run after phases 1/2: they repair flagged fits with gated refits, then phase 3 imposes the
neighbour consensus. It accepts any decomposition pickle, though.

Deviations from the paper (checked against the published ApJ version, review of PR #3 / issue #2):

1. Matching operates on gausspyplus's *final fitted* components (``amplitudes_fit`` /
   ``means_fit`` / ``fwhms_fit``), not GDCluster's own pre-fit derivative-spectroscopy initial
   guesses (Sect. 2.1). gausspyplus does not persist per-sightline initial guesses at the
   spatial-fitting stage; this is the same input phases 1/2 already operate on.
2. ``mu_e_c`` (the central component's line-center uncertainty in Eq. 13) is the fitted mean
   uncertainty ``means_fit_err`` (lmfit stderr), with a configurable fallback
   (``gdcluster_mean_error_fallback``) when it is missing, zero or not finite, and an optional
   cap (``gdcluster_mean_error_cap``, off by default) -- not Eq. 12's analytic
   noise-propagation error for the derivative-spectroscopy estimate, which has no equivalent in
   gausspyplus's lmfit-based fitting.
3. The paper's Gaussian is parameterized by standard deviation ``sigma`` (their Eq. 1), while
   gausspyplus stores/fits FWHM throughout. All similarity/bound arithmetic below converts
   FWHM -> sigma via ``CONVERSION_STD_TO_FWHM`` and back.
4. The neighborhood ("angular radius of twice the angular resolution") is a circular disk in
   pixel space, not the square/rectangular block ``get_neighbors`` returns natively; see
   ``get_neighbors_within_radius``.
5. The paper does not specify how an "inferred Gaussian" for a missing component (Sect. 2.2) is
   computed from the matched neighbors, nor how components from different neighboring LoSs are
   grouped together first. Unmatched neighbor components are grouped with the paper's own
   similarity (Eqs. 13-14, against the group's median mean and sigma, with ``mu_e = 0``; see
   ``_group_by_similarity``), a group's support is the number of distinct neighboring sightlines
   in it, and each qualifying group's *median* amp/mean/fwhm is used.
11. Neighbor availability: masked/NaN neighbors (``N_components`` is None) and pixels outside
    the map are not available; neighbors with 0 components are available and give no support.
    ``min_comp`` is the paper's absolute count by default. Its strictness depends on the radius
    and pixel sampling: the paper's 2-beam radius at about 3 pixels per beam gives about 100
    neighbors, a radius of 2.5 pixels gives 20, and a corner pixel far fewer. The optional
    ``gdcluster_min_comp_fraction`` scales the threshold with the neighbors available (see
    ``effective_min_comp``); phase 3 logs how many sightlines had fewer available neighbors
    than ``min_comp``.
6. Parameter bounds for surviving central components are the min/max of the matched neighbors'
   values. By default (``gdcluster_strict_neighbor_bounds = False``) they are widened to include
   the central component's own current value. This changes the paper's method for outliers: a
   component whose value lies outside its neighbors' range is not pulled back into it. With
   ``gdcluster_strict_neighbor_bounds = True`` the bounds are the neighbors' min/max only, as in
   the paper, and the initial value is clipped into them. Bounds that degenerate to a single
   point (every matched value numerically identical) are widened by a small epsilon, since lmfit
   rejects a parameter whose min equals its max.
7. If the refit yields zero valid components (all filtered out by the standard quality checks),
   or if there is nothing to fit at all (no surviving or added components), the previous fit for
   that spectrum is left unchanged. The paper would leave such a sightline empty. A sightline
   with no consensus components is never refit with the weak, wide prior alone.
8. Numeric defaults for the optional weak/wide HI prior (``gdcluster_insert_weak_wide_prior``)
   are not specified by the paper (which only says "small upper bound for A and large lower
   bound for sigma"); see ``build_weak_wide_prior``. Its amplitude's lower bound is GaussPy+'s
   removal threshold ``snr_fit * rms``, because any weaker component is deleted by the quality
   control. With the default ``gdcluster_weak_wide_prior_amp_max_factor = 0.3`` the prior's upper
   amplitude bound (0.9 rms for ``snr = 3``) lies below that threshold, so no prior is inserted
   and a warning is logged; a factor above ``snr_fit / snr`` (0.5 by default) is needed. Its
   width floor is ``gdcluster_weak_wide_prior_fwhm_min_factor * min_fwhm`` channels, which is
   narrow for warm HI at fine channel widths.
9. One gpy+ "standard guardrail" is kept despite the "always accept" design (point 7 above): a
   refit is rejected -- the previous fit is retained -- if it introduces or worsens negative
   residual features (``N_neg_res_peak``), the same diagnostic ``gp_plus.check_for_negative_residual``
   computes for every fit and that phases 1/2's own ``_choose_new_fit`` already guards against via
   their flag comparison. A negative residual trough means the fitted model oversubtracts real
   flux -- a correctness defect, not a structural choice GDCluster's spatial consensus should be
   allowed to trade off. No other flag (blended components, rchi2, residual normality) is
   guarded this way; those remain "always accept" per the paper's design.
10. The refit uses the neighbour bounds of step 5 in every least-squares call, including the
    refit after GaussPy+'s quality control removes a component (``gp_plus.get_best_fit_model``).
    That quality control (Riener+ 2019, Sect. 3.2.1) is kept, so a component can still be
    removed for failing it. GaussPy+'s residual-peak search, which phases 1/2 run after every
    refit, is skipped: it would add components without neighbour support.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment

from gausspyplus.decomposition.gaussian_functions import CONVERSION_STD_TO_FWHM
from gausspyplus.definitions.spectrum import Spectrum
from gausspyplus.spatial_fitting.grouping import get_neighbors

if TYPE_CHECKING:
    from gausspyplus.spatial_fitting.spatial_fitting import SpatialFitting


def line_center_separation(
    mean_central: float,
    sigma_central: float,
    mean_neighbor: float,
    sigma_neighbor: float,
    mean_error_central: float,
    r_vdiff: float,
) -> float:
    """Relative line-center separation between a central and a neighboring Gaussian component.

    Liu & Du 2025, Eq. 13:
    mu_sep = |mu_c - mu_o| / (r_vdiff * min(sigma_c, sigma_o) + mu_e_c)

    :param sigma_central: Standard deviation (not FWHM) of the central component.
    :param sigma_neighbor: Standard deviation (not FWHM) of the neighboring component.
    :param mean_error_central: Line-center uncertainty of the central component (mu_e_c).
    :param r_vdiff: Hyper-parameter r_v_diff (default 1.22, "Rayleigh criterion").
    """
    return abs(mean_central - mean_neighbor) / (r_vdiff * min(sigma_central, sigma_neighbor) + mean_error_central)


def similarity(mu_sep: float) -> float:
    """Similarity between two Gaussian components from their relative line-center separation.

    Liu & Du 2025, Eq. 14: s = 1 - mu_sep**2 if mu_sep <= 1, else 0.
    """
    return 1 - mu_sep**2 if mu_sep <= 1 else 0.0


def match_one_neighbor(
    central_means: Sequence[float],
    central_sigmas: Sequence[float],
    central_mean_errors: Sequence[float],
    neighbor_means: Sequence[float],
    neighbor_sigmas: Sequence[float],
    r_vdiff: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the one-to-one assignment between the components of a central and one neighboring LoS.

    Liu & Du 2025, Sect. 2.2: "we construct a similarity matrix from Equation 14 and solve a
    one-to-one assignment problem. The objective is to maximize the sum of the selected
    similarities" -- done here per (central, single neighboring LoS) pair. Maximizing
    sum(similarity) is equivalent to minimizing sum(-similarity), which is what
    ``linear_sum_assignment`` solves directly.

    :return: (central_indices, neighbor_indices, similarities) for every pair returned by the
        assignment solver -- including pairs with zero similarity, i.e. not a real match.
        Callers should filter on ``similarities > 0``.
    """
    n_central, n_neighbor = len(central_means), len(neighbor_means)
    if n_central == 0 or n_neighbor == 0:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([])

    similarity_matrix = np.zeros((n_central, n_neighbor))
    for c in range(n_central):
        for o in range(n_neighbor):
            mu_sep = line_center_separation(
                mean_central=central_means[c],
                sigma_central=central_sigmas[c],
                mean_neighbor=neighbor_means[o],
                sigma_neighbor=neighbor_sigmas[o],
                mean_error_central=central_mean_errors[c],
                r_vdiff=r_vdiff,
            )
            similarity_matrix[c, o] = similarity(mu_sep)

    row_ind, col_ind = linear_sum_assignment(-similarity_matrix)
    return row_ind, col_ind, similarity_matrix[row_ind, col_ind]


def get_neighbors_within_radius(location: Tuple[int, int], shape: Tuple[int, int], radius: float) -> np.ndarray:
    """Indices of all valid neighboring pixels within a circular radius (in pixels).

    Reuses ``get_neighbors`` (a square/rectangular neighborhood out to ``ceil(radius)`` pixels,
    ``gausspyplus/spatial_fitting/grouping.py``, unmodified) and filters to a circular disk,
    matching Liu & Du 2025's "angular radius" (Sect. 2.2) rather than a square block.
    """
    n_neighbors = int(np.ceil(radius))
    indices, coordinates = get_neighbors(
        location=location,
        shape=shape,
        n_neighbors=n_neighbors,
        return_indices=True,
        return_coordinates=True,
    )
    if indices.size == 0:
        return indices
    distances = np.linalg.norm(coordinates - np.array(location), axis=1)
    return indices[distances <= radius]


def _bounds_from_matches(
    matched_values: Sequence[float], own_value: float, include_own_value: bool = True
) -> Tuple[float, float]:
    """Min/max of matched neighbor values, by default widened to include the component's own value.

    Liu & Du 2025, Sect. 2.2, step 5: parameter bounds are "the range defined by the minimum and
    maximum values of the corresponding parameters of the kinematically close neighbors".

    With ``include_own_value=True`` (setting ``gdcluster_strict_neighbor_bounds=False``, the
    default) the range is widened to include ``own_value``. This lets an outlier component keep
    its own value, so it is a deviation from the paper (deviation 6). With
    ``include_own_value=False`` the bounds are the neighbors' min/max only, as in the paper, and
    the caller clips the initial value into them (lmfit requires min <= value <= max).
    """
    values = list(matched_values) + ([own_value] if include_own_value else [])
    return min(values), max(values)


def _widen_degenerate_bounds(lo: float, hi: float, min_width: float = 1e-6) -> Tuple[float, float]:
    """Ensure a non-zero-width bound interval; lmfit requires ``min < max`` for every parameter.

    Bounds derived purely from matched-neighbor (and inferred-group) values can degenerate to a
    single point -- e.g. every matched neighbor and the component's own value are numerically
    identical -- which lmfit rejects with "Parameter 'pN' has min == max" (observed in practice
    on real data). Widening by a small epsilon in that case never changes a normal,
    non-degenerate bound.
    """
    if hi > lo:
        return lo, hi
    eps = max(abs(lo) * 1e-6, min_width)
    return lo - eps, hi + eps


def _group_by_similarity(means: np.ndarray, sigmas: np.ndarray, r_vdiff: float) -> List[List[int]]:
    """Group components by line-centre similarity (Liu & Du 2025, Eqs. 13-14), not by an absolute separation.

    Components are taken in order of increasing mean. Each joins the current group if its similarity (Eq. 14,
    with ``mu_e = 0``) to the group's median mean and median sigma is positive, else it starts a new group.
    Comparing with the group median rather than the last member stops a chain of overlapping components from
    merging separate structures into one group.

    :return: Lists of indices into ``means``, one list per group.
    """
    groups: List[List[int]] = []
    for i in np.argsort(means, kind="stable"):
        if groups:
            group = groups[-1]
            mu_sep = line_center_separation(
                mean_central=float(np.median(means[group])),
                sigma_central=float(np.median(sigmas[group])),
                mean_neighbor=float(means[i]),
                sigma_neighbor=float(sigmas[i]),
                mean_error_central=0.0,
                r_vdiff=r_vdiff,
            )
            if similarity(mu_sep) > 0:
                group.append(int(i))
                continue
        groups.append([int(i)])
    return groups


def _median_group_values(
    unmatched_components: List[Tuple[float, float, float, int]],
    min_comp: float,
    r_vdiff: float,
) -> List[Dict]:
    """Group unmatched neighboring components and infer missing central components.

    Liu & Du 2025, Sect. 2.2: "if the number of neighbors is greater than min_comp, a Gaussian
    inferred from neighbors is added to the central LoS." The paper does not specify how
    components from different neighboring LoSs are grouped together, nor how the inferred
    Gaussian's parameters are computed. Unmatched components (each an (amp, mean, fwhm, neighbor
    index) tuple) are grouped with the paper's own similarity measure (``_group_by_similarity``).
    A group qualifies if the number of distinct neighboring *sightlines* in it is greater than
    ``min_comp`` (one neighbor contributing two components counts once). The *median* of each
    qualifying group is taken as the inferred component's initial guess; the group's min/max
    supplies its fit bounds (step 5).

    :return: One dict per inferred component with keys 'amp'/'mean'/'fwhm' (medians, fwhm in
        FWHM units) and 'amp_bounds'/'mean_bounds'/'fwhm_bounds' (group min/max).
    """
    if not unmatched_components:
        return []

    amps, means, fwhms, neighbors = (np.array(x) for x in zip(*unmatched_components))

    inferred = []
    for group in _group_by_similarity(means, fwhms / CONVERSION_STD_TO_FWHM, r_vdiff):
        # Liu & Du 2025: components are added only if their support is *greater than* min_comp
        # (the removal criterion in step 3 uses "*smaller than* min_comp" for the complementary
        # direction) -- both boundaries are taken literally from the paper's wording.
        if len(set(neighbors[group].tolist())) <= min_comp:
            continue
        group_amps, group_means, group_fwhms = amps[group], means[group], fwhms[group]
        amp_bounds = _widen_degenerate_bounds(max(0.0, float(np.min(group_amps))), float(np.max(group_amps)))
        mean_bounds = _widen_degenerate_bounds(float(np.min(group_means)), float(np.max(group_means)))
        fwhm_bounds = _widen_degenerate_bounds(max(0.0, float(np.min(group_fwhms))), float(np.max(group_fwhms)))
        inferred.append(
            {
                "amp": float(np.median(group_amps)),
                "mean": float(np.median(group_means)),
                "fwhm": float(np.median(group_fwhms)),
                "amp_bounds": list(amp_bounds),
                "mean_bounds": list(mean_bounds),
                "fwhm_bounds": list(fwhm_bounds),
            }
        )
    return inferred


def mean_error_for_matching(error: Optional[float], fallback: float, cap: Optional[float]) -> float:
    """The line-centre uncertainty ``mu_e_c`` used in Eq. 13 (deviation 2).

    A missing, zero or non-finite lmfit error is replaced by ``fallback`` (a NaN would otherwise make every
    similarity zero and remove the component). With ``cap`` set, larger errors are capped: for blended
    components the lmfit error can reach several channels and would make matching permissive.
    """
    if error is None or not np.isfinite(error) or error <= 0:
        error = fallback
    return error if cap is None else min(error, cap)


def effective_min_comp(min_comp: int, min_comp_fraction: Optional[float], n_available: int) -> float:
    """The support threshold for one sightline.

    By default (``min_comp_fraction = None``) this is the paper's absolute ``min_comp``. With a fraction set, it is
    ``min(min_comp, ceil(min_comp_fraction * n_available))``, so sightlines at map edges or next to masked regions
    (fewer available neighbors) need proportionally the same support as interior ones.
    """
    if min_comp_fraction is None:
        return min_comp
    return min(min_comp, max(1, int(np.ceil(min_comp_fraction * n_available))))


def weak_wide_prior_is_feasible(snr: float, snr_fit: float, amp_max_factor: float) -> bool:
    """Whether a weak, wide prior can survive GaussPy+'s quality control at all.

    GaussPy+ removes every fitted component with ``amp < snr_fit * rms`` (Riener+ 2019,
    Sect. 3.2.1). The prior's amplitude is capped at ``amp_max_factor * snr * rms``, so it can only
    survive if that cap lies above ``snr_fit * rms``. With the defaults (``snr = 3``,
    ``snr_fit = snr / 2``, ``amp_max_factor = 0.3``) it does not: the cap is 0.9 rms, below the
    1.5 rms floor.
    """
    return amp_max_factor * snr > snr_fit


def build_weak_wide_prior(
    spectrum: Spectrum,
    snr: float,
    snr_fit: float,
    min_fwhm: float,
    amp_max_factor: float,
    fwhm_min_factor: float,
) -> Optional[Dict]:
    """A single weak, wide Gaussian prior component, or ``None`` if it could never survive the fit.

    Liu & Du 2025, Sect. 2.2: "several weak and wide Gaussians, with a small upper bound for A
    and a large lower bound for sigma, can be manually inserted as priors before the fitting
    process ... We recommend adding at least one Gaussian to every LoS of pervasive HI emission,
    and no additional components for CO data." Numeric bounds are not specified by the paper;
    ``amp_max_factor``/``fwhm_min_factor`` (settings ``gdcluster_weak_wide_prior_*``) are
    configurable.

    The amplitude's lower bound is GaussPy+'s removal threshold ``snr_fit * rms``: any lower
    amplitude is deleted by the quality control anyway (see ``weak_wide_prior_is_feasible``). If
    the upper bound ``amp_max_factor * snr * rms`` is not above that floor, no prior is returned.
    The FWHM floor is ``fwhm_min_factor * min_fwhm`` channels (not a velocity width).
    """
    if not weak_wide_prior_is_feasible(snr=snr, snr_fit=snr_fit, amp_max_factor=amp_max_factor):
        return None
    amp_min = snr_fit * spectrum.rms_noise
    amp_max = amp_max_factor * snr * spectrum.rms_noise
    fwhm_min = fwhm_min_factor * min_fwhm
    return {
        "amp_ini": 0.5 * (amp_min + amp_max),
        "mean_ini": float(np.mean(spectrum.channels)),
        "fwhm_ini": 1.5 * fwhm_min,
        "amp_bounds": [amp_min, amp_max],
        "mean_bounds": [float(spectrum.channels[0]), float(spectrum.channels[-1])],
        "fwhm_bounds": [fwhm_min, None],
    }


def refit_spectrum_gdcluster(self: "SpatialFitting", index: int, i: int) -> List:
    """Phase 3 (GDCluster-style) refit of a single spectrum against its spatial neighbors.

    Implements Liu & Du 2025, Sect. 2.2, steps 1-7 (see module docstring for
    the full list of deviations from the paper). Unlike phases 1/2, the new fit is accepted if
    it succeeds without an AICc/flag-based accept/reject gate -- with one exception (deviation
    9): a refit that introduces or worsens negative residual features is rejected, keeping the
    previous fit.

    Uses the same call-signature convention as ``SpatialFitting.refit_spectrum_phase_1/2`` (an
    unbound function taking ``self`` explicitly) so it can be dispatched the same way by
    ``parallel_processing.py``.

    :param index: Index ('index_fit' keyword) of the spectrum that will be refit.
    :param i: List index into ``self.locations_refit`` for this spectrum.
    :return: [index, fit_results, neighbor_indices, is_refit_attempted], matching the phase 1/2
        result-tuple convention: ``fit_results`` is ``None`` if the spectrum was left unchanged.
    """
    location = self.locations_refit[i]
    neighbor_indices = get_neighbors_within_radius(
        location=location, shape=self.shape, radius=self.gdcluster_neighbor_radius
    )
    #  Masked/NaN neighbors (N_components is None) are not available. Neighbors with 0 components are: they
    #  give no support, which is what makes an isolated component in empty sky unsupported (Sect. 2.2).
    neighbor_indices = np.array(
        [idx for idx in neighbor_indices if self.decomposition["N_components"][idx] is not None],
        dtype=int,
    )

    if neighbor_indices.size == 0:
        return [index, None, neighbor_indices, False]
    min_comp = effective_min_comp(
        min_comp=self.gdcluster_min_comp,
        min_comp_fraction=self.gdcluster_min_comp_fraction,
        n_available=neighbor_indices.size,
    )

    central_amps = list(self.decomposition["amplitudes_fit"][index] or [])
    central_means = list(self.decomposition["means_fit"][index] or [])
    central_fwhms = list(self.decomposition["fwhms_fit"][index] or [])
    central_mean_errs_raw = list(self.decomposition["means_fit_err"][index] or [])
    central_sigmas = [fwhm / CONVERSION_STD_TO_FWHM for fwhm in central_fwhms]
    central_mean_errs = [
        mean_error_for_matching(err, self.gdcluster_mean_error_fallback, self.gdcluster_mean_error_cap)
        for err in central_mean_errs_raw
    ]

    matched_neighbor_params: Dict[int, List[Tuple[float, float, float]]] = {c: [] for c in range(len(central_means))}
    unmatched_neighbor_components: List[Tuple[float, float, float, int]] = []

    for n_idx in neighbor_indices:
        n_amps = self.decomposition["amplitudes_fit"][n_idx] or []
        n_means = self.decomposition["means_fit"][n_idx] or []
        n_fwhms = self.decomposition["fwhms_fit"][n_idx] or []
        n_sigmas = [fwhm / CONVERSION_STD_TO_FWHM for fwhm in n_fwhms]

        row_ind, col_ind, sims = match_one_neighbor(
            central_means=central_means,
            central_sigmas=central_sigmas,
            central_mean_errors=central_mean_errs,
            neighbor_means=n_means,
            neighbor_sigmas=n_sigmas,
            r_vdiff=self.gdcluster_r_vdiff,
        )

        matched_neighbor_col_indices = set()
        for c, o, s in zip(row_ind, col_ind, sims):
            if s <= 0:
                continue
            matched_neighbor_params[c].append((n_amps[o], n_means[o], n_sigmas[o]))
            matched_neighbor_col_indices.add(o)

        for o in range(len(n_means)):
            if o not in matched_neighbor_col_indices:
                unmatched_neighbor_components.append((n_amps[o], n_means[o], n_fwhms[o], int(n_idx)))

    fit_components: Dict[str, Dict] = {}

    #  Step 3: remove central components with too little neighbor support; keep the rest with
    #  bounds from step 5 ("smaller than min_comp" is removed, so ">= min_comp" is kept).
    for c in range(len(central_means)):
        matches = matched_neighbor_params[c]
        if len(matches) < min_comp:
            continue
        match_amps, match_means, match_sigmas = zip(*matches)
        include_own = not self.gdcluster_strict_neighbor_bounds
        amp_min, amp_max = _bounds_from_matches(match_amps, central_amps[c], include_own)
        mean_min, mean_max = _bounds_from_matches(match_means, central_means[c], include_own)
        sigma_min, sigma_max = _bounds_from_matches(match_sigmas, central_sigmas[c], include_own)
        amp_bounds = _widen_degenerate_bounds(max(0.0, amp_min), amp_max)
        mean_bounds = _widen_degenerate_bounds(mean_min, mean_max)
        fwhm_bounds = _widen_degenerate_bounds(
            max(0.0, sigma_min * CONVERSION_STD_TO_FWHM), sigma_max * CONVERSION_STD_TO_FWHM
        )
        fit_components[str(len(fit_components) + 1)] = {
            #  With strict bounds the own value can lie outside them: start from the nearest bound.
            "amp_ini": float(np.clip(central_amps[c], *amp_bounds)),
            "mean_ini": float(np.clip(central_means[c], *mean_bounds)),
            "fwhm_ini": float(np.clip(central_fwhms[c], *fwhm_bounds)),
            "amp_bounds": list(amp_bounds),
            "mean_bounds": list(mean_bounds),
            "fwhm_bounds": list(fwhm_bounds),
        }

    #  Step 4: add components the neighbors agree exist but are missing centrally.
    for inferred in _median_group_values(
        unmatched_components=unmatched_neighbor_components,
        min_comp=min_comp,
        r_vdiff=self.gdcluster_r_vdiff,
    ):
        fit_components[str(len(fit_components) + 1)] = {
            "amp_ini": inferred["amp"],
            "mean_ini": inferred["mean"],
            "fwhm_ini": inferred["fwhm"],
            "amp_bounds": inferred["amp_bounds"],
            "mean_bounds": inferred["mean_bounds"],
            "fwhm_bounds": inferred["fwhm_bounds"],
        }

    spectrum = Spectrum(
        intensity_values=self.data[index],
        channels=self.channels,
        rms_noise=self.errors[index][0],
        signal_intervals=self.signal_intervals[index],
        noise_spike_intervals=self.noise_spike_intervals[index],
    )

    if not fit_components:
        #  Deviation 7: every component was removed as noise and nothing qualified to be added.
        #  The previous fit is left unchanged; in particular the sightline is not refit with the
        #  weak, wide prior alone, which would replace N real components by one faint one.
        return [index, None, neighbor_indices, False]

    #  Step 7 (optional): pre-insert a weak, wide prior component next to the consensus components. Only in
    #  the first pass: in later passes a surviving prior is an ordinary component of the central fit.
    if self.gdcluster_insert_weak_wide_prior and getattr(self, "_gdcluster_pass", 1) == 1:
        prior = build_weak_wide_prior(
            spectrum=spectrum,
            snr=self.snr,
            snr_fit=self.decomposition["improve_fit_settings"].snr_fit,
            min_fwhm=self.min_fwhm,
            amp_max_factor=self.gdcluster_weak_wide_prior_amp_max_factor,
            fwhm_min_factor=self.gdcluster_weak_wide_prior_fwhm_min_factor,
        )
        if prior is not None:
            fit_components[str(len(fit_components) + 1)] = prior

    #  Step 6: refit the original (unsmoothed) spectrum once, with the adjusted component set and
    #  the neighbour bounds. GaussPy+'s quality control still removes components that fail its
    #  criteria (the bounds are kept for that refit), but there is no residual-peak search: it would
    #  add components without neighbour support and undo steps 3 and 4 (deviation 10).
    fit_results = self._gaussian_fitting(spectrum=spectrum, fit_components=fit_components, search_residual_peaks=False)

    #  Deviation 9 / gpy+ standard guardrail: never accept a refit that introduces or worsens
    #  negative residual features, even though phase 3 otherwise always accepts a successful
    #  refit. Mirrors the diagnostic phases 1/2's own `_choose_new_fit` already guards against.
    if fit_results is not None:
        n_neg_res_before = self.decomposition["N_neg_res_peak"][index] or 0
        if fit_results["N_neg_res_peak"] > n_neg_res_before:
            fit_results = None

    return [index, fit_results, neighbor_indices, True]
