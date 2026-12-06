# Review: Phase 3 (GDCluster consensus refit) on `phase3-gdcluster`

Issue: #2 · PR: #3 (`phase3-gdcluster` → `refactor`) · Reviewed commit: `d199ed9` · Date: 2026-12-06

Scope: `gausspyplus/spatial_fitting/gdcluster.py`, the Phase 3 hooks in `spatial_fitting.py`,
`SettingsGDCluster` and its `[phase 3]` config section, the new tests and `tests/eval_gdcluster_continuity.py`.
The branch is reviewed on its own terms. No code was changed; fixes become follow-up issues once the
maintainer has decided.

## Sources and versions read

| Paper | Version read | Sections read in full |
|---|---|---|
| Liu & Du 2025, GDCluster | **Published**: ApJ 994, 76 (2025 Nov 20), doi:10.3847/1538-4357/ae0b5f (arXiv:2509.16572 is the preprint) | §2.1 end (Eqs. 9–12), **§2.2**, §2.3, hyperparameter list, Table 1, Fig. 1 caption, §3.1–3.2 data set-up |
| Riener et al. 2019, GaussPy+ | **Published**: A&A 628, A78, doi:10.1051/0004-6361/201935519 | §3.2.1 (in-built quality control), §3.3 intro, §3.3.1 (phase 1, incl. grouping and the F_tot/AICc acceptance) |
| Koch et al. 2021 | **arXiv preprint** (arXiv:2104.02678, "Preprint 7 April 2021"); the published MNRAS version (doi:10.1093/mnras/stab981) was not read | §3.2 (multi-Gaussian model, stages 1–3), §3.3 |

All three are in the maintainer's Zotero library. The Koch+ 2021 entry has the arXiv preprint attached rather than
the MNRAS version; replace it if the published text is wanted. Note for the code: the module docstring and
settings cite only "arXiv:2509.16572"; they should cite the ApJ paper.

## Summary

The implementation is clean and well separated from phases 1/2. It has no settings-attribute shadowing (checked
programmatically against every settings dataclass), it follows the existing `init`/`func` parallel pattern, and
it documents its deviations honestly. The core matching (Eqs. 13–14, one-to-one assignment per neighbour,
circular neighbourhood, removal/addition thresholds) follows §2.2 correctly.

But the branch is **not ready to release**. CI is red. Reading the new config section silently changes phase 1/2
settings. The neighbour-derived bounds, which are the heart of §2.2, are dropped whenever GaussPy+'s quality
control or residual-peak search runs. The paper's HI-specific feature (the weak, wide prior) never survives the
fit and only makes results worse. The `refit_gdcluster` switch is read by nothing.

**Counts: 5 must-fix · 8 should-fix · 7 could-fix.**

Evidence comes from the test suite (`pytest --cov`, 40 passed locally), CI run 47612896421 on PR #3, the
evaluation script, and three small probes on the 5×5 GRS test field (described inline; the probe scripts are not
committed).

---

## Must fix before v1.0.0

### M1. CI fails: the "flag off" golden test asserts exact float equality across platforms
- **Where:** `tests/test_workflow.py:310` (`assert data_new == data_golden`), golden `tests/golden/phase1_pre_gdcluster.pickle`.
- **What:** All four CI jobs (Python 3.10–3.13) fail on this one test; the other 39 pass. The golden was captured
  on macOS/Accelerate, and CI runs Linux/OpenBLAS. CLAUDE.md ("Platform drift") already documents that lmfit
  results differ slightly between the two and that the spatial refit loop amplifies this.
- **Paper link:** none (test infrastructure). It guards the claim that phases 1/2 (Riener+ 2019 §3.3) are unchanged.
- **Fix:** Keep the intent ("phase 3 code changes nothing in phase 1") but make the test platform-independent.
  Either compare with `assert_stats_match` and the same tolerances as `test_spatial_fitting_phase_1`, or, better,
  drop the stored golden and assert that the new phase 1 output equals the existing phase 1 output produced
  earlier in the same run (both computed on the same machine).

### M2. Reading the `[phase 3]` section resets `[spatial fitting]` overrides to their `[DEFAULT]` values
- **Where:** `gausspyplus/spatial_fitting/spatial_fitting.py:76` → `gausspyplus/definitions/config_file.py:93`.
- **What:** `configparser` includes every `[DEFAULT]` key in each section's `.items()`. `SpatialFitting.__init__`
  now reads `[spatial fitting]` and then `[phase 3]`, so any `[DEFAULT]` key that `[spatial fitting]` overrode
  is re-applied with its `[DEFAULT]` value. Probe: with `[DEFAULT] use_ncpus = 4` and
  `[spatial fitting] use_ncpus = 1`, `SpatialFitting(config_file=...)` gives `use_ncpus = 1` without a
  `[phase 3]` section and **4 with one**. `config_file.make` now always writes `[phase 3]`, so every newly
  generated config file is affected, **including runs that use only phases 1/2**. The new tests do not catch it:
  `tests/test_config_file.py` checks only the phase 3 keys.
- **Paper link:** Riener+ 2019 §3.3. Phase 1/2 behaviour must not depend on the presence of phase 3.
- **Fix:** For the optional section, set only the keys defined in that section, e.g. iterate over
  `config._sections["phase 3"]` or skip keys whose value equals `config.defaults()`. Add a regression test with an
  overridden `[DEFAULT]` key.

### M3. Neighbour-derived bounds are silently dropped, and components without neighbour support are added
- **Where:** `spatial_fitting.py:1591` (`get_best_fit_model` with bounds) → `decomposition/gp_plus.py:454`
  (`_check_params_fit` is called **without** `params_min`/`params_max`, so after any component removal the refit
  runs with lmfit's default bounds). `spatial_fitting.py:1605` (`check_for_peaks_in_residual`, called with
  `params_min=None, params_max=None`) adds new components from residual peaks and refits them all without bounds;
  the result is kept whenever its AICc is lower.
- **What:** §2.2 defines the refit as "the Gaussian parameters of the central components are constrained within
  the range defined by the minimum and maximum values of the corresponding parameters of the kinematically close
  Gaussians", using a component set fixed by neighbour consensus (remove if support < `min_comp`, add if
  > `min_comp`). Here, any component that fails a quality check (`gp_plus.py:170–197`) and any significant
  residual peak triggers a fully unbounded refit, which can also add components with no neighbour support at all.
  Probe (5×5 GRS field, radius 2.5, defaults): 25 bounded and **30 unbounded** least-squares calls in one phase 3
  pass. This is not listed among the module docstring's deviations. The docstring (deviation 7) and the
  `spatial_fitting_gdcluster` docstring present the fit as a single bounded refit.
- **Fix:** (a) Thread `params_min`/`params_max` through `get_best_fit_model` → `_check_params_fit` (the function
  already accepts and trims them; the caller just doesn't pass them). That is a bug for phases 1/2 too, which also
  pass bounds; fix it with care for their goldens. (b) For phase 3, skip `check_for_peaks_in_residual`, or keep
  it only for peaks that the neighbours support. (c) Document whatever remains as a deviation.

### M4. The weak, wide HI prior never survives the fit, and turning it on makes the fit worse
- **Where:** `gdcluster.py:255–280` (`build_weak_wide_prior`), `:400–407`; defaults `definitions.py:678`
  (`amp_max_factor = 0.3`), `:687` (`fwhm_min_factor = 4.0`); removal at `gp_plus.py:182`.
- **What:** The prior's amplitude ceiling is `0.3 × snr × rms = 0.9 rms` (with `snr = 3`). GaussPy+ removes every
  component with `amp < snr_fit × rms`, where `snr_fit = snr/2 = 1.5` by default (Riener+ 2019 §3.2.1). So the
  prior is **always** discarded. Removing it triggers the unbounded refit from M3. Probe (5×5 GRS, prior on vs
  off): 0 weak/wide components survive in either run, total components 63 → 59, unbounded fits 30 → 52.
  Separately, `fwhm_min = 4 × min_fwhm = 4 channels` is not "wide" for HI in general. §2.2 asks for a "large lower
  bound for σ", and the warm HI the prior targets has FWHM ≳ 20 km/s: about 14 channels at HI4PI's 1.49 km/s and
  about 200 at CRAFTS' 0.1 km/s. The fixed 4-channel floor is too narrow for those data sets, and phase 3 is meant
  for HI (Liu & Du recommend the prior "to every LoS of pervasive H I emission"; Koch+ 2021 §3.2.1 reports
  σ > 30 km/s features in M31).
- **Fix:** Exempt the prior from the `snr_fit` and significance removal, or set its amplitude floor to `snr_fit`
  (and say so in the docs). Express its width floor in physical terms (a user-set velocity or a multiple of a
  data-derived width) rather than `min_fwhm` channels. Add a test that a prior component can survive on a
  synthetic spectrum with a weak broad component.

### M5. `refit_gdcluster` is a public switch that nothing reads
- **Where:** `definitions.py:616`; no reader anywhere in `gausspyplus/` (only tests set it).
- **What:** Its description says "Run phase 3 of the spatially coherent refitting". Setting it to `True` in
  `[phase 3]` does nothing; phase 3 runs only when `spatial_fitting_gdcluster()` is called, whatever the flag says.
  The config schema becomes public API at v1.0.0, so a dead switch is hard to remove later.
- **Fix:** Either wire it up (for example, `spatial_fitting_gdcluster()` raises or warns if it is `False`, or a
  pipeline driver honours it), or remove it before release.

---

## Should fix before v1.0.0

### S1. Widening the bounds to include the component's own value defeats the constraint for outliers (deviation 6)
- **Where:** `gdcluster.py:165–175` (`_bounds_from_matches`), used at `:358–360`.
- **What:** §2.2 bounds each parameter by the min/max of the matched neighbours. The code widens that range to
  include the central component's current value, calling it "an implementation necessity … does not change the
  paper's substance". It does change it: the components the paper's bounds are meant to pull back are exactly
  the ones whose current value lies outside the neighbours' range. Example: neighbours' means span [40, 41], own
  mean 45 → bounds [40, 45], and the refit is free to stay at 45. lmfit's requirement (min ≤ value ≤ max) can be
  met by clipping the **initial value** into the neighbour range instead.
- **Fix:** Use the neighbours' min/max as bounds and clip `*_ini` into them. Keep `_widen_degenerate_bounds` for
  the zero-width case.

### S2. `min_comp` is an absolute count, so its strictness depends on the radius, the pixel sampling and edges
- **Where:** `gdcluster.py:355` (removal), `:235` (addition); defaults `definitions.py:633` (`min_comp = 6`) and
  `:642` (`gdcluster_neighbor_radius`, required, no default).
- **What:** Liu & Du's `min_comp = 6` (Table 1, the same for HI and CO) goes with a radius of "twice the angular
  resolution". For CRAFTS (3′ beam, 1′ pixels, §3.2) that is a radius of about 6 pixels and about 110 neighbours,
  so 6 supporters is about 5 %. With the radius of 2.5 pixels used in the tests and the eval script, an interior
  pixel has 20 neighbours (30 % needed) and a corner pixel 7. At radius 2 a corner pixel has 5 neighbours, below
  `min_comp`, so every component lacks support and the sightline is silently left unchanged
  (`gdcluster.py:409–411`). Sightlines next to masked/NaN regions sit between these cases: a real component
  present in all 5 of 5 available neighbours is **removed**. Nothing logs how many sightlines had fewer than
  `min_comp` neighbours available.
- **Fix:** Log (and count in the summary) sightlines with `n_available < min_comp`. Consider an effective
  threshold `min(min_comp, ceil(f × n_available))`. In the setting's description, document that 6 assumes the
  paper's 2-beam radius at roughly 3 pixels per beam.

### S3. Support for an added component counts components, not neighbouring sightlines; grouping is not width-aware
- **Where:** `gdcluster.py:345–347` (unmatched components pooled without their neighbour index), `:220–236`
  (grouped with `group_fit_solutions` and counted with `len(group_amps)`).
- **What:** §2.2 adds a component when "the number of neighbors is greater than `min_comp`". Here one neighbour
  that contributes two unmatched components to the same velocity group counts twice. The grouping also uses
  GaussPy+'s friends-of-friends rule with an absolute `mean_separation` (default 2 channels, Riener+ 2019 §3.3.1),
  not the width-relative Eqs. 13–14 that GDCluster uses everywhere else. At fine HI channel widths (CRAFTS
  0.1 km/s) this fragments one structure into many groups. With about 100 neighbours spanning a broad HI feature,
  the friends-of-friends rule can chain separate components into one group whose median falls between them.
- **Fix:** Carry the neighbour index with each unmatched component and count unique sightlines. Group with the
  Eq. 14 similarity (e.g. against the group median σ) instead of `mean_separation`. Record the remaining choice
  in deviation 5.

### S4. Isolated components survive when every neighbour is empty
- **Where:** `gdcluster.py:305–311`.
- **What:** Neighbours with `N_components == 0` are dropped from the neighbour list before matching. If all
  neighbours are empty (real emission-free sky around one noise spike), the function returns early and keeps the
  central components. In §2.2 an empty neighbourhood is the clearest case of insufficient support ("likely due
  to noise and is therefore removed"). The filter conflates "no valid neighbours" (NaN or out of map) with
  "neighbours with no emission".
- **Fix:** Exclude only `N_components is None` (masked/NaN) neighbours. Empty neighbours count as available but
  give no support.

### S5. `gdcluster_max_iterations > 1` does not do what its description says
- **Where:** `spatial_fitting.py:395–454`; description `definitions.py:660–667`.
- **What:** The description says extra passes "re-run the procedure on spectra whose neighbor set changed". The
  loop actually refits **all** `indices_refit` again, stopping only when no spectrum changes, and phase 3 always
  accepts, so that practically never happens. With the prior enabled, a new prior is inserted in every pass, on
  top of earlier ones that were matched and kept. Passes are Jacobi-style: each pass reads a frozen snapshot of
  the decomposition. That is good, because results don't depend on `use_ncpus` or order, but it isn't documented.
  Koch+ 2021 §3.2.3, for comparison, sweeps forwards and backwards.
- **Fix:** Implement "only spectra with a changed neighbourhood" (as phases 1/2 do with `mask_refitted`), or
  correct the description. Document the snapshot semantics. Test `max_iterations = 2`.

### S6. Tests cover lines, not the behaviour that matters
- **Coverage** (`pytest --cov`, local run, 40 passed): `gdcluster.py` 96 % (115 statements, 5 missed); phase 3
  block of `spatial_fitting.py` mostly covered. The missed lines are exactly the edge paths: `gdcluster.py:160`
  (no neighbours in radius), `:311` (no non-empty neighbours), `:401` (weak/wide prior, never run in any test),
  `:411` (nothing left to fit), `:423` (negative-residual guardrail actually rejecting a refit);
  `spatial_fitting.py:353` (phase 3 logging), `:366` (`mask` argument), `:368` (`pixel_range`), `:412–413`
  (worker error), `:454` (early break).
- **Not tested at all:** `refit_spectrum_gdcluster` on a constructed case. Nothing checks that an isolated
  component is removed, that a consensus component is added, or that the bounds actually reach lmfit (which
  would have caught M3). Also untested: edge/corner sightlines with a small radius (S2), NaN/blank spectra in the
  neighbourhood, a refit that fails (`_gaussian_fitting` returns `None`), a refit that returns *more* components
  (M3), `use_ncpus > 1`, and the `[DEFAULT]` interaction in config round-trips (M2). There is also no golden for
  phase 3's own output statistics, so future changes to phase 3 results go unnoticed.
- **Order dependence:** `test_gdcluster_phase3_never_worsens_negative_residuals` reads the phase-2 pickle produced
  by an earlier test (the Tier 5 issue in CLAUDE.md). No test pickles are committed, so in a fresh checkout this
  test fails when run on its own.
- **Fix:** Add unit tests on small synthetic `SpatialFitting` stubs for the cases above, a phase 3
  `assert_stats_match` golden, and fixtures that build the prerequisite pickles. `pytest-cov` is not in the dev
  dependency group; add it, so coverage can be rerun from the lockfile.

### S7. `eval_gdcluster_continuity.py` does not show what its docstring claims
- **What it does:** It perturbs only the **decomposition dict**, not the data. Spurious components are written
  into the fit results with no matching signal in the spectrum, and "missing" components are deleted from the fit
  while their signal stays in the data. It then compares phase 1 and phase 3 starting from that dict.
- **What it shows:** Synthetic 9×9 field: component-count jump rate 11.1 % (perturbed) → 11.1 % (phase 1) →
  0.0 % (phase 3); mean |Δv| to neighbours 0.457 → 0.457 → 0.455 channels. Phase 1 changes nothing because its
  flags are computed from dict entries (rchi2, p-value, AICc) that the perturbation didn't update: it selected 3 of
  81 spectra and refit 1. Phase 3 refits all 81 spectra from the data, so **any** unconditional refit would undo
  dict-only perturbations. The run does not isolate the consensus logic of §2.2. On the real 5×5 GRS field it
  shows a jump rate of 16 % → 16 % (phase 1) → 0 % (phase 3), but a *worse* centroid smoothness than phase 1
  (30.28 vs 25.65 channels; raw 29.96). The smoothness metric uses `means[0]`, which has arbitrary order, so that
  number is not meaningful either way.
- **Fix:** Inject perturbations into the **spectra**, and add a control arm that refits every spectrum without
  neighbour information. Use the brightest component for the smoothness metric. Report AICc/rchi2 changes too.
  Until then, do not cite the script as evidence that phase 3 beats phases 1/2.

### S8. "Always accept" raises AICc for a large share of spectra; report it prominently
- **Where:** `gdcluster.py:415–425`, `spatial_fitting.py:415–432`.
- **What:** As designed (§2.2 has no acceptance test), phase 3 replaces the fit even when it is statistically
  worse. On the 5×5 GRS field, AICc went **up for 10 of 25** refit spectra (down for 12). On the synthetic field
  it went up for 4 of 81. The run log reports these counts, but the output pickle has no per-spectrum record of
  which fits got worse. By contrast, GaussPy+ phase 1 accepts a refit only if the flag total F_tot does not
  increase and AICc decides ties (Riener+ 2019 §3.3.1), and Koch+ 2021 §3.2.3 replaces a fit only for ΔBIC > 10.
  The single negative-residual guardrail kept here (deviation 9) is consistent with Riener+ 2019 §3.2.2–3.3.1 and
  well justified.
- **Fix:** Store the pre-phase-3 AICc (or a "phase 3 worsened AICc" flag) per spectrum in the `_sf-p3` pickle, so
  users can inspect or revert those fits. An opt-in ΔAICc gate is listed as C2.

---

## Could fix (or document) before v1.0.0

- **C1. Large lmfit errors inflate the matching window (deviation 2).** `gdcluster.py:318`. `mu_e_c` comes from
  the lmfit stderr. For blended components it can be large: up to 5.1 channels in the raw GRS decomposition and
  7.6 after phase 3. That widens the Eq. 13 denominator and makes matches permissive. Koch+ 2021 §3.2 stresses the
  strong parameter covariance of overlapping HI Gaussians, so this will be worse for HI. Eq. 12's error in the
  paper is a sub-channel propagation term. A stderr of `NaN` (truthy) passes the fallback check and gives zero
  similarity, so the component is **removed**. Consider capping `mu_e_c` (e.g. at `σ_c` or a few channels) and
  treating non-finite values like zero.
- **C2. Optional acceptance gate.** An opt-in ΔAICc/ΔBIC threshold (default off, keeping the paper's behaviour)
  would let HI users follow the practice of Koch+ 2021 §3.2.3.
- **C3. `refit_iteration` is reset.** `_initialize` (`spatial_fitting.py:148`) zeroes it, so `_sf-p3` output loses
  the phase 1/2 history. That matches phase 2's existing behaviour but should be documented, or the history kept
  in a separate key.
- **C4. Rerun naming.** Running phase 3 on its own output gives `…_sf-p3_sf-p3` (`spatial_fitting.py:275` strips
  only `_sf-p1`/`_sf-p2`). Inputs are never overwritten, so it is safe to rerun, but phase 3 is not idempotent.
  Also strip `_sf-p3`.
- **C5. Radius validation.** `gdcluster_neighbor_radius < 1` yields no neighbours, and phase 3 becomes a silent
  no-op ("tried 0"). Validate in `_check_settings_gdcluster` (`spatial_fitting.py:257`) and warn below about 1.5.
- **C6. Logging.** `set_up_logger` uses `logging.basicConfig`, which configures only once per process, so a
  phase 3 run in the same session as phase 1 logs into the phase 1 file (an existing issue). Silencing
  matplotlib's DEBUG output (`utils/output.py`) is fine.
- **C7. Map the paper's hyperparameters in the docs.** Liu & Du's σ_min (Table 1: 1.5 km/s for HI, i.e. "the
  spectrum resolution" by default) corresponds to GaussPy+'s `min_fwhm` (in channels, FWHM). Their SNR_0/2/4
  belong to their own derivative spectroscopy and have no Phase 3 equivalent. State both in the module docstring
  so users don't hunt for them.

---

## Checklist answers (issue #2)

### Science logic: §2.2 step by step

| §2.2 step | Code | Verdict |
|---|---|---|
| Relative line-centre separation, Eq. 13, with σ (not FWHM) and `mu_e_c` | `gdcluster.py:74–92`, σ conversion `:317, :327` | As in the paper (deviation 3 handled correctly); `mu_e_c` source differs (deviation 2, C1) |
| Similarity, Eq. 14 | `:95–100` | As in the paper |
| One-to-one assignment maximising Σs, per neighbour | `:103–141` (`linear_sum_assignment(-S)`), zero-similarity pairs filtered at `:340` | As in the paper |
| Neighbours within "twice the angular resolution" | `:144–162` (disk in pixels, user-set radius) | As in the paper (deviation 4); radius left to the user, required. Strictness depends on it (S2) |
| Remove central components with support < `min_comp` | `:353–356` | As in the paper, but empty neighbours wrongly excluded (S4) |
| Add an inferred component when support > `min_comp` | `:375–389`, `_median_group_values` `:193–252` | Paper underspecified (deviation 5); support counting and grouping should change (S3) |
| Bounds = min/max of matched neighbours | `:165–175`, `:357–373` | **Deviates**: widened to the own value (S1), then lost in the quality-control and residual-peak refits (M3) |
| Fit the original (unsmoothed) spectrum | `:391–415` | As in the paper |
| Weak, wide prior(s) for HI, none for CO | `:255–280`, `:400–407` | Implemented but always removed (M4) |
| (implicit) Single pass, always accept | `:415–425`; `spatial_fitting.py:395` | Single pass by default; always accept except the negative-residual guardrail (deviation 9, justified); multi-pass mis-described (S5) |

Assessment of the module docstring's deviations: **1** (operates on final fits, not initial guesses) is justified,
and it is how phases 1/2 work. **2** is justified, but see C1. **3** and **4** are correct. **5** is reasonable in
principle but needs S3. **6** is *not* "an implementation necessity" and changes results (S1). **7** is reasonable.
**8**: the defaults are inert (M4). **9** is justified. **Missing** from the list: the residual-peak search and the
unbounded quality-control refits (M3).

### Coexistence with GaussPy+ phases 1/2 (Riener+ 2019 §3.3)
- **Ordering and inputs:** Phase 3 accepts any decomposition pickle (raw, `_sf-p1`, `_sf-p2`). The tests chain it
  after phase 2, the sensible order: phases 1/2 repair flagged fits with gated refits, then phase 3 imposes
  consensus. Recommend documenting that order.
- **Outputs:** A separate `…_sf-p3<suffix>.pickle` with the same keys as phases 1/2, so `Finalize` can consume it.
  The naming convention is tested.
- **Bypassed gate:** Phase 3 skips the F_tot flag comparison and AICc tie-break of §3.3.1 by design, keeping only
  the negative-residual guard. That is faithful to GDCluster, but the cost (S8) should be visible per spectrum.
  Flags are recomputed before and after only for reporting (`_flag_counts_for_reporting`), which is good.
- **Isolation:** Phase 3 code paths do not alter phase 1/2 logic. **But** the new config section does (M2), and
  the shared `_gaussian_fitting` bound-dropping bug (M3) affects all three phases.
- **Rerun safety:** Inputs are never overwritten and results don't depend on `use_ncpus` (snapshot passes), so
  reruns are safe. Phase 3 is not idempotent (C4).

### Defaults

| Setting | What it does | Paper | For HI? |
|---|---|---|---|
| `refit_gdcluster = False` | Nothing (M5) | n/a | Opt-in is right; wire it or drop it |
| `gdcluster_r_vdiff = 1.22` | Eq. 13 width scale (Rayleigh) | 1.22 for all tracers (Table 1) | Fine |
| `gdcluster_min_comp = 6` | Support threshold to keep/add | 6 for all tracers (Table 1), with a 2-beam radius | Only right at the paper's sampling (about 100 neighbours); too strict for small radii and edges (S2) |
| `gdcluster_neighbor_radius = None` (required) | Neighbourhood disk, pixels | 2 × angular resolution | Requiring it is good; suggest `2 × beam_FWHM / pixel` in the error text (already there) and validate (C5) |
| `gdcluster_mean_error_fallback = 1.0` ch | `mu_e_c` when stderr is 0 or missing | n/a (Eq. 12 analytic) | Fine; add a cap and NaN handling (C1) |
| `gdcluster_max_iterations = 1` | Number of passes | Single pass | Default fine; >1 mis-described (S5) |
| `gdcluster_insert_weak_wide_prior = False` | Adds a broad, weak component | "At least one … every LoS of pervasive HI", none for CO | Off is right for CO; for HI the feature does not work (M4) |
| `…_amp_max_factor = 0.3` | Prior amplitude ≤ 0.3·snr·rms | "small upper bound" | Below `snr_fit` and always removed (M4) |
| `…_fwhm_min_factor = 4.0` | Prior FWHM ≥ 4·`min_fwhm` channels | "large lower bound for σ" | Too narrow for HI at most channel widths (M4) |

GaussPy+'s own defaults that Phase 3 inherits (`snr = 3`, `snr_fit = 1.5`, `significance = 5`, `min_fwhm = 1`
channel, `mean_separation = 2` channels; Riener+ 2019 §3.2.1, §3.3.1) are reasonable for HI. Two of them conflict
with Phase 3's assumptions: `snr_fit` (M4) and the absolute `mean_separation` (S3).

### Tests
See S6 for coverage numbers and gaps, and S7 for what the evaluation script does and doesn't show. Config
round-trip: section writing, reading and backward compatibility are tested; the `[DEFAULT]` interaction is not (M2).

### Code quality
- **Parallel state:** Phase 3 follows the module-level `init`/`func` pattern exactly (`parallel_processing.py`,
  `refit_spectrum_gdcluster`). The start method is forced to `fork`, so `mp_params` reaches the workers; worker
  exceptions are caught and logged (`spatial_fitting.py:411–413`, untested). The in-function import at `:398`
  mirrors phases 1/2 and avoids a circular import. Fine, but untested with `use_ncpus > 1`.
- **Settings shadowing:** None. No `SettingsGDCluster` field collides with any method or property of
  `SpatialFitting` or its bases, or with fields of the other settings dataclasses (checked programmatically).
  Prefixing fields with `gdcluster_` is a good convention; keep it.
- **Logging:** Phase 3 has its own header, before/after flag tables and per-pass statistics; good. See C6 for the
  existing `basicConfig` limitation.
- **Shared mutable state:** `_gaussian_fitting` mutates `self.decomposition["improve_fit_settings"].max_amp` for
  each spectrum (an existing pattern). Harmless under fork, but worth noting for any future thread-based
  parallelism.

## Suggested follow-up issues
1. M1 + S6: platform-independent "flag off" test; phase 3 unit tests and goldens; `pytest-cov` in dev group.
2. M2: optional-section config reading must not re-apply `[DEFAULT]`.
3. M3 + S1: keep neighbour bounds through the quality-control refit; no unbounded residual-peak additions in
   phase 3; clip initial values instead of widening bounds.
4. M4: make the weak/wide HI prior survive; express its width physically; test it on synthetic HI.
5. M5 + S5: wire or remove `refit_gdcluster`; fix or re-document `gdcluster_max_iterations`.
6. S2–S4: neighbour support counting (available vs `min_comp`, unique sightlines, empty neighbours, Eq. 14
   grouping).
7. S7–S8: a fair evaluation with data-level perturbations and a control arm; per-spectrum AICc record.
