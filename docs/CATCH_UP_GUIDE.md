# Catch-up guide

For an astronomer who knows Gaussian decomposition but not this code. It describes the `refactor` branch at commit
`6836794` (December 2026); every statement was checked against the code there, and where the other documentation
says something else, [section 8](#8-where-the-other-documentation-disagrees-with-the-code) lists it.

**Reading order:** sections 1 and 2 (20 minutes), then the worked example (3), then the questions (9). Use 4 (parameters),
5 (differences from the original), 6 (code map) and 7 (known problems) as reference. Read 4 and 7 before setting up a new cube.

## 1. The idea on one page

![Simple diagram of the phases](images/catch_up_guide/phases_simple.svg)

A least-squares fit of several Gaussians needs a number of components and a first guess for each. GaussPy+ automates both:

1. The **first guesses** come from the curvature of the spectrum: a peak, even one hidden in a shoulder, is a minimum of
   the second derivative. Derivatives amplify noise, so the spectrum is smoothed first. *How much* to smooth is the only
   thing that is trained ("machine learning" here means finding two numbers, `alpha1` and `alpha2`).
2. The **number of components** is decided by tests: each component must be significant, and an extra one is kept only
   if it lowers the corrected Akaike criterion (AICc), which trades a better fit against more parameters.
3. Each spectrum is first fitted alone. The **neighbours** are then used to repair doubtful fits, because gas is
   resolved over several pixels and the number and velocities of components should change smoothly.

Everything inside the pipeline is in **channels** (means, FWHMs, and every width or separation parameter).
Only the final table and maps are in km/s.

## 2. The phases in detail

![Detailed diagram of the phases](images/catch_up_guide/phases_detailed.svg)

`<cube>` is the name of the FITS file without its extension. All folders are created in `dirpath_gpy`.

| Phase | Call | Reads | Writes |
|---|---|---|---|
| 1a Training set | `GaussPyTrainingSet.decompose_spectra()` | FITS cube | `gpy_training/<cube>-training_set-<n>_spectra.pickle` |
| 1b Training | `GaussPyTraining.training()` | training set | returns `(alpha1, alpha2)`; log in `gpy_log/` |
| 2 Prepare | `GaussPyPrepare.prepare_cube()` | FITS cube | `gpy_prepared/<cube>.pickle` |
| 3 Decompose | `GaussPyDecompose.decompose()` | prepared pickle, alphas | `gpy_decomposed/<cube><suffix>_fit_fin.pickle` |
| 4 Refit, phase 1 | `SpatialFitting.spatial_fitting()` | prepared + `_fit_fin` | `..._fit_fin_sf-p1.pickle` |
| 5 Refit, phase 2 | `SpatialFitting.spatial_fitting(continuity=True)` | prepared + `_sf-p1` | `..._fit_fin_sf-p2.pickle` |
| 6 Refit, phase 3 (optional) | `SpatialFitting.spatial_fitting_gdcluster()` | prepared + `_sf-p2` | `..._fit_fin_sf-p3.pickle` |
| 7 Finalize | `Finalize.finalize_dct()`, `make_table()`, `make_cube()`, `produce_*_map()` | prepared + any decomposition | `gpy_decomposed/..._finalized.dat`, `gpy_decomposed/FITS/`, `gpy_maps/` |

Each phase writes a new file and leaves the earlier ones alone, so you can compare or restart from any of them.

### Phase 1: training set and training

*Why:* the best smoothing depends on the line widths in channels and on the noise, so it must be learnt from data like yours.

- **Training set.** Spectra are taken in random order (fixed by `random_seed`). Local maxima above `snr` times the noise
  become starting components of a simple least-squares fit; insignificant or too narrow components are dropped one at a
  time. A spectrum is kept if its reduced chi-square is below `rchi2_limit`, until `n_spectra` are found. These fits play
  the part of the truth, so look at some of them: a poor training set gives poor alphas.
- **Training.** Gradient descent varies `alpha1` and `alpha2` (the width, in channels, of the smoothing kernel) and
  maximises F1 = 2 *N*<sub>correct</sub> / (*N*<sub>guessed</sub> + *N*<sub>true</sub>). It compares only the *first
  guesses* with the training fits: position within 1 σ, FWHM within 0.3 to 2.5 times, amplitude below 10 times the true value.
- *Result:* two numbers. On the full GRS field it now converges to 2.70 and 5.31 (F1 = 71%); the tutorials use
  2.58 and 5.14 from an older run. The difference is unimportant, as section 3 shows.

### Phase 2: prepare

*Why:* every later test is in units of the noise, and chi-square should be computed only where there may be signal.

- **Noise.** Noise rarely stays on one side of zero for long, so runs of too many consecutive channels with the same sign
  are treated as signal and masked, with some padding. `p_limit` sets how unlikely such a run must be. High peaks go too, and
  the rms comes from what is left. If at most 10% of the channels remain, or the rms is below 0.1 times the average of the
  cube, the average is used.
- **Signal ranges.** A run of positive channels counts as signal if its peak exceeds `snr` and its integrated
  signal-to-noise exceeds `significance`. Ranges are padded by `pad_channels` at a time until they hold `min_channels`.
- **Noise spikes.** Negative features deeper than `snr_noise_spike` times the rms are excluded from the fit quality.
- Blank channels are replaced with random noise. Real, broad absorption would be treated as a spike or as signal by the noise mask.

### Phase 3: decompose

**3a, AGD.** *Why:* it supplies the first guesses. A component is proposed where the data exceed the `snr` threshold and
the smoothed second derivative has a sufficiently deep minimum. `alpha1` finds the narrow components; they are
subtracted, and the residual is searched again with the larger `alpha2` for the broad ones. All are then fitted together.

**3b, improved fitting.** *Why:* AGD alone misses many components (see section 3). Still one spectrum at a time:

1. *Quality control.* Remove components with amplitude below `snr_fit`, significance below `significance`, FWHM outside
   `min_fwhm` to `max_fwhm`, or centre outside the spectrum, and refit. For a Gaussian the significance is
   0.75 (amplitude / rms) √FWHM, so a narrow line needs a higher peak than a broad one.
2. *Add* a component at each significant positive peak in the residual.
3. *Replace* a component that causes a negative residual feature by two narrower ones.
4. *Split* a component at least `fwhm_factor` times broader than the second broadest.
5. *Merge* two blended components: closer than `separation_factor` × the smaller FWHM. The default, 0.849 FWHM, is 2 σ.

Each change is kept only if the AICc drops. If the residual still does not look like Gaussian noise
(p-value below `min_pvalue`), the sequence runs once more. `log_gplus` records what helped (1 to 4 for steps 2 to 5).

### Phase 4: spatial refitting, phase 1

*Why:* the least-squares solution of one noisy spectrum is not unique; neighbours show which solution is plausible.

A spectrum is **flagged** if it has blended components, negative residual features, a component much broader than the
others or than those of its neighbours, a non-Gaussian residual, or a number of components unlike the 8 neighbours.
For each flagged spectrum the code tries, in this order: replacing only the bad interval with one neighbour's
components; using one neighbour's whole solution; using the average of the grouped components of all neighbours.
Within one round it stops at the first *kind* of attempt that applies.

A new fit is **accepted** if the total flag value does not increase and either the AICc does not rise or
the residual is compatible with noise. The second route means phase 1 may choose a slightly worse but simpler fit.
Rounds repeat until the number of refits stops falling or `max_refitting_iteration` is reached.

### Phase 5: spatial refitting, phase 2

*Why:* phase 1 compares numbers of components; phase 2 compares their *velocities* over a larger area.

For every spectrum the code looks 2 pixels out in four directions (horizontal, vertical, both diagonals), with weights
that fall with distance (`weight_factor`). Where the neighbours agree on centroids it defines velocity intervals and the expected number of
components in each. If the spectrum disagrees, it is refitted from an immediate neighbour that has the right number. The agreement
required starts at 0.83 and falls in steps of 1/6 to `min_weight`, so the clearest cases are settled first.

### Phase 6: spatial refitting, phase 3 (optional, off by default)

*Why:* phases 1 and 2 only touch suspicious spectra and swap whole solutions. This step, after GDCluster
(Liu & Du 2025, ApJ 994, 76), works on **every** spectrum and on single components.

Components are matched with those of all neighbours within `gdcluster_neighbor_radius` pixels. One that fewer than
`gdcluster_min_comp` neighbours share is dropped; one that more than that many share is added. The spectrum is then refitted
within the range spanned by its neighbours. There is **no AICc test**: a fit is rejected only if it is empty or
adds negative residual features. Parameters can end on their bounds, and then their fit error is 0, which means *not determined*.
Set `refit_gdcluster = True` to run it after phase 2, or call the method yourself.

### Phase 7: finalize

*Why:* science needs km/s and one row per component. `finalize_dct()` recomputes the flags, `make_table()` writes
position, amplitude, `VLSR`, velocity dispersion (not FWHM), integrated intensity, errors, fit quality and flags.
`processing/component_arrays.py` gives the same in arrays per pixel for use in Python. By default the flags use
the *default* spatial settings; pass the ones you used through `dct_params`.

## 3. Worked example

The cube is the 30 × 30 pixel corner of `data/grs-test_field.fits` (¹³CO, 424 channels, ships with the repository).
From the repository root:

```bash
poetry run python docs/scripts/catch_up_example.py            # about 2 minutes; add --train to learn the alphas, --full for the whole field
poetry run python docs/scripts/catch_up_diagrams.py           # the two diagrams
```

Figures go to `docs/images/catch_up_guide/`, the pipeline's own files to a temporary folder (or `--output`). `--reuse` keeps
phases that are already done, for changes to the figures. Fits differ slightly between platforms, so your counts may differ by a few.

**One spectrum.** (a) Prepare finds one signal range. (b) Only one minimum of the second derivative passes the threshold, so
(c) AGD proposes one component and the brightest emission is left unfitted. (d) The residual peaks supply the other three.
In all spectra blue is a component and orange the sum.

![One spectrum through prepare and decompose](images/catch_up_guide/one_spectrum.png)

**The map.** Number of components per pixel after each phase, for 900 spectra:

![Maps of the number of components](images/catch_up_guide/component_maps.png)

| | decompose | phase 1 | phase 2 | phase 3 |
|---|---|---|---|---|
| components | 2081 | 2067 | 2083 | 2594 |
| mean step in *N* between adjacent pixels | 0.63 | 0.51 | 0.47 | 0.62 |
| mean reduced chi-square | 1.167 | 1.178 | 1.172 | 1.131 |
| spectra with blended components | 118 | 30 | 33 | 172 |
| spectra with a broad component | 271 | 176 | 187 | 238 |

Phases 1 and 2 barely change the total, but they make neighbouring pixels agree and pay for it with a slightly higher
chi-square. AGD without the improved fitting finds only 1376 components. Phase 3 adds a quarter more components, many
blended: on this cube it does *not* make the map smoother. The phase 3 settings are those of the tutorial (radius 4.2 pixels).

**Two refits.** Top: phase 1 replaces four components by two, as in the neighbours. Bottom: phase 2 replaces one by
three. Neither the simpler nor the more complex answer always wins; the neighbours decide.

![Spectra before and after refitting](images/catch_up_guide/refit_examples.png)

**What the parameters do.** One setting changed at a time, on the 100 spectra of `grs-test_field_10x10.fits`:

![Effect of single settings on the number of components](images/catch_up_guide/parameter_effects.png)

`snr` and `significance` decide the answer. Doubling both alphas changes 272 components to 274,
because the improved fitting repairs poor first guesses. Spend your time on the first two and on `min_fwhm`, not on the training.

## 4. Main parameters

All are attributes of the stage objects, or keys of a `.ini` file. The full list with descriptions is in
[`definitions/definitions.py`](../gausspyplus/definitions/definitions.py). "chan" marks values in channels: rescale them
to your channel width.

| Parameter (default) | Used in | What it changes | When to change it |
|---|---|---|---|
| `snr` (3) | all | minimum peak signal-to-noise; also sets `snr_fit` = `snr`/2, `snr_negative` and the AGD thresholds unless given | higher for a clean, incomplete catalogue; lower only with well-behaved noise |
| `significance` (5) | all | minimum integrated signal-to-noise of a component or signal range | the main control on faint, broad components |
| `min_fwhm` (1, chan) | training set, decompose, refits | narrowest component kept | raise to your spectral resolution, or to about 2 channels |
| `max_fwhm` (None, chan) | same | broadest component kept | set it if baseline ripples are fitted; leave open for warm HI |
| `n_spectra` (100), `rchi2_limit` (1.5), `order` (6, chan) | training set | size and strictness of the training set; `order` is how many channels a peak must dominate on each side | more spectra for varied fields; `rchi2_limit` 1.2 in the tutorial; `order` near the narrowest line width |
| `two_phase_decomposition` (True) | training, decompose | search for narrow and broad components separately | False if all lines have similar widths |
| `alpha1_initial` (3), `alpha2_initial` (6) (chan) | training | starting point of the descent | if training stops at a low F1 |
| `alpha1`, `alpha2` (none) | decompose | smoothing before the peak search | take from training; must be set |
| `p_limit` (0.02) | prepare, training set | how unlikely a same-sign run must be to be masked as signal; a fraction, so 2% | correlated channels make long runs common; check the noise map |
| `pad_channels` (5), `min_channels` (100) (chan) | prepare | width of the channel range used for the fit quality | cubes with fewer than `min_channels` channels use no signal mask at all |
| `snr_noise_spike` (5) | prepare | which negative features are ignored | if there is real absorption or strong interference |
| `improve_fitting` (True) | decompose | step 3b | keep on |
| `refit_neg_res_peak`, `refit_broad`, `refit_blended` (True) | decompose, phases 1 to 2 | treat that feature as a fault to repair | **HI: see below** |
| `fwhm_factor` (2), `separation_factor` (0.849) | decompose, flags | what counts as broad, blended | instead of switching the step off |
| `max_ncomps` (None) | decompose, refits | maximum number per spectrum | rarely; a cap hides a poor threshold |
| `min_pvalue` (0.01) | decompose, phases 1 to 2 | when a residual counts as non-Gaussian | if most spectra are flagged, the noise is probably not white |
| `max_diff_comps` (1), `max_jump_comps` (2), `n_max_jump_comps` (1) | phase 1 | how different from the neighbours *N* may be | larger where structure really changes from beam to beam |
| `mean_separation` (2), `fwhm_separation` (4) (chan) | phases 1 to 2 | how close components must be to be grouped | rescale first; the tutorial uses `mean_separation` 4 in phase 2 |
| `min_weight` (0.5) | phase 2 | how much agreement forces a change | higher (0.6 in the tutorial) changes fewer spectra |
| `max_refitting_iteration` (30) | phases 1 to 2 | cap on the rounds | rarely reached |
| `gdcluster_neighbor_radius` (none, pixels), `gdcluster_min_comp` (6) | phase 3 | the neighbourhood and how many must agree | radius near one beam; scale `min_comp` with the number of pixels inside it |
| `main_beam_efficiency` (None) | finalize | divides the intensities | give a fraction, e.g. 0.64 |
| `use_ncpus` (None) | all | processes; None means 75% of the CPUs | set it on shared machines |

Two rules that are easy to miss:

- **Refits use the settings stored in the decomposition file.** Changing `snr`, `significance` or `min_fwhm` on `SpatialFitting`
  does not change the refits of phases 1 to 3. Decompose again instead.
- `rchi2_limit` has no effect on the decomposition, only on the training set and the optional `refit_rchi2` / `flag_rchi2`.

**For HI**, such as J1403: a narrow (cold) component on top of a broad (warm) one is expected, not a fault. The
steps "broad" and "blended" were made for CO and will remove exactly that. Set **all four** of `refit_broad`, `refit_blended`,
`flag_broad`, `flag_blended` to False (or raise `fwhm_factor`), and give the flags to `Finalize` as well. Convert every
"chan" value using your channel width. If the pixels oversample the beam, neighbours are not independent, so agreement
between them (phases 1 to 3) proves less than it seems. This guide has not been tested on the J1403 cube.

## 5. What differs from the original GaussPy+

"Original" is v0.2, the `master` branch. Most of the refactoring is by its author, Manuel Riener; the rest is from this fork.

| Change | Why |
|---|---|
| Flat modules split into `preparation`, `training`, `decomposition`, `spatial_fitting`, `processing`, `plotting`, `definitions` | easier to find and test; the [changelog](../CHANGELOG.md) maps old names to new |
| `Model` and `Spectrum` objects replace long argument lists; settings are dataclasses | a fit and its statistics stay together; defaults are in one file |
| Poetry with a lock file, Python 3.10 to 3.13, numpy 2; a real test suite on four Python versions | v0.2 does not run on current numpy |
| **Pickle formats unchanged** | old results can still be read |
| Signal ranges padded by a constant amount (v0.2 padded more at each pass) | v0.2 overshot `min_channels`; ranges, and so chi-square, change slightly |
| Broad flag compares widths with a tolerance | identical fits are not refitted for rounding differences |
| Phase 2 index error fixed; user bounds kept when a component is removed; the comparison of *N* with neighbours masks correctly | wrong results or crashes in v0.2 |
| Phase 3 (GDCluster) | component-wise spatial coherence |
| Training runs on Python 3.13, returns the alphas and respects `use_ncpus` | it was broken or only printed them |
| Cubes with decreasing velocity axis handled (negative `CDELT3`) | wrong sign in moment maps and widths |
| `components_to_arrays`, `pipeline_template.ipynb` | results in km/s without reading pickles by hand |

Some behaviour was also lost by accident: items marked † in section 7.

## 6. Code map

Paths are relative to [`gausspyplus/`](../gausspyplus).

| To understand | Read |
|---|---|
| settings and defaults | `definitions/definitions.py`; `.ini` files: `definitions/config_file.py` |
| one spectrum, one fit | `definitions/spectrum.py: Spectrum`, `definitions/model.py: Model` |
| training set | `training/training_set.py: GaussPyTrainingSet.decompose`, `determine_gaussian_fit_models` |
| training | `training/gradient_descent.py: train`, `objective_function`, `compare_parameters`; started by `training/training.py` |
| noise | `preparation/noise_estimation.py: determine_noise`, `determine_maximum_consecutive_channels` |
| signal ranges, spikes | `preparation/determine_intervals.py: get_signal_ranges`, `get_noise_spike_ranges` |
| prepare one spectrum | `preparation/prepare.py: GaussPyPrepare.prepare_spectrum` |
| AGD | `decomposition/agd_decomposer.py: AGD`, `_initial_guess`, `_determine_derivatives` |
| improved fitting | `decomposition/gp_plus.py: try_to_improve_fitting` (the sequence), `_check_params_fit` (quality control), `check_for_peaks_in_residual`, `check_for_negative_residual`, `_check_for_broad_feature`, `_check_for_blended_feature` |
| significance, chi-square, AICc, p-value | `decomposition/fit_quality_checks.py` |
| phase 1 | `spatial_fitting/spatial_fitting.py: determine_spectra_for_flagging`, `refit_spectrum_phase_1`, `_choose_new_fit` (acceptance) |
| flags, grouping, neighbours | `spatial_fitting/flags.py`, `spatial_fitting/grouping.py` |
| phase 2 | `spatial_fitting/spatial_fitting.py: _check_continuity_centroids`, `_check_for_required_components`, `refit_spectrum_phase_2` |
| phase 3 | `spatial_fitting/gdcluster.py: refit_spectrum_gdcluster`; its docstring lists the deviations from the paper |
| table, maps, model cube | `processing/finalize.py: Finalize`; arrays: `processing/component_arrays.py: components_to_arrays` |
| multiprocessing | `parallel_processing/parallel_processing.py: init`, `func` |

To follow one spectrum, read `parallel_processing.decompose_one`, then `AGD`, then `try_to_improve_fitting`.

## 7. Known problems in the code

Found while writing this guide and *not fixed*. † marks a regression from v0.2. "Run" means reproduced by running it, "read"
means seen in the code only. Details are on issue #25.

| Problem | Checked | What to do |
|---|---|---|
| † Phase 1 cannot locate a negative residual: it looks in an empty model, so it always replaces the whole spectrum | run | nothing; the result is valid but less local |
| † `flag_ncomps = False` makes every phase 1 refit fail with only a printed message, and `Finalize` stop with an error | run | leave it True; raise `max_diff_comps` and `max_jump_comps` instead |
| † Setting `refit_broad = False` no longer switches `flag_broad` off (same for the other pairs) | run | set both |
| † `fwhm_factor_refit` has no effect | read | use `fwhm_factor` |
| † Decompose counts negative residual features without the significance test: 150 spectra instead of 4 on the GRS field. Phase 1 therefore tries needless refits | run | nothing; the acceptance test still applies |
| † With several negative residual features, only the last alternative is compared | read | |
| Change in component jumps is computed with the old *N*, so it never counts for or against a refit (also in v0.2) | read | |
| "Too different from neighbours" flags too many components, not too few, in its median test | read | the jump test catches some |
| Phase 2 always reports "Tried to refit 0 spectra" | run | read the "refitted" number |
| The training set's processes go on fitting the rest of the cube in the background after `n_spectra` is reached (also in v0.2) | run | run it in its own Python process |
| `GaussPyTrainingSet` with a `.pickle` input stops with an error | run | give it the FITS cube |
| `mask_out_ranges` as a tuple stops prepare with an error | run | give a list: `[[0, 100], [150, 200]]` |
| `Finalize.make_cube()` fails if called first | run | call `finalize_dct()` before it |
| `rms_from_data`, `overwrite`, `params_from_data` and `exclude_means_outside_channel_range` are never used; existing files are always overwritten | read | copy results you want to keep |

## 8. Where the other documentation disagrees with the code

| Where | It says | The code |
|---|---|---|
| FAQ | `mask_out_ranges` as a tuple of lists | needs a list |
| FAQ | `ncomps_max`, `n_cpus` | `max_ncomps`, `use_ncpus` |
| README, FAQ | for HI, switch off only `refit_*` (README) or only `flag_*` (FAQ) | they are independent; both are needed |
| README, FAQ | refits use only unflagged neighbours | neighbours *not selected for refitting*; all flagged ones are left out only with `exclude_flagged = True` |
| `definitions.py` | `main_beam_efficiency` in percent | a fraction: 64 instead of 0.64 makes intensities 100 times too small |
| `definitions.py` | `p_limit` in percent | a fraction (0.02 = 2%) |
| `definitions.py` | `average_rms` is the average *data* | the average *noise* |
| `gp_plus._check_for_blended_feature` | blended if closer than a standard deviation interval | `separation_factor` × the smaller FWHM |
| CHANGELOG | two intentional changes of behaviour since v0.2 | also those in section 5 and the regressions in section 7 |
| CLAUDE.md | training is slow on macOS because it spawns processes | only if nothing has imported `parallel_processing`, which switches to `fork` |
| GRS notebook | change the call to `cf.make(all_keywords=True)` | it is already that |
| `CONTRIBUTING.md` | links and contact of the original repository | this is a fork |

## 9. Check your understanding

<details><summary>1. What exactly is learnt in the training?</summary>
Two smoothing widths in channels, chosen so that the first guesses best match simple fits of a sample of spectra. Nothing about the gas, and no final fit.
</details>
<details><summary>2. Why do doubled alphas hardly change the result, while a different <code>snr</code> does?</summary>
Alphas affect only first guesses, and the improved fitting adds what is missing at residual peaks. <code>snr</code> also sets which components are allowed to stay.
</details>
<details><summary>3. A component has amplitude 3 rms and FWHM 4 channels. Is it kept with the defaults?</summary>
No. Its significance is 0.75 × 3 × √4 = 4.5, below 5, although its amplitude passes <code>snr_fit</code> = 1.5. With FWHM 9 it would have 6.8 and stay.
</details>
<details><summary>4. Can phase 1 make the chi-square of a spectrum worse? Can phase 3?</summary>
Yes, both. Phase 1 accepts a higher AICc if the flags do not get worse and the residual still looks like noise. Phase 3 has no such test at all.
</details>
<details><summary>5. What does phase 2 check that phase 1 does not?</summary>
Whether component velocities agree with neighbours up to 2 pixels away in four directions. Phase 1 looks at flags and at the number of components in the 8 adjacent pixels.
</details>
<details><summary>6. You raise <code>significance</code> on <code>SpatialFitting</code> and nothing much happens. Why?</summary>
Refits use the settings stored in the decomposition file. Decompose again.
</details>
<details><summary>7. Which settings must change for HI with cold gas inside warm gas, and why?</summary>
<code>refit_broad</code>, <code>refit_blended</code>, <code>flag_broad</code> and <code>flag_blended</code> to False, because that configuration looks like a fault to the defaults; and all values in channels, to your channel width.
</details>
<details><summary>8. A component in a phase 3 file has an error of 0. Is it very precise?</summary>
No. The parameter ended on a bound set by its neighbours, so no error could be determined.
</details>
<details><summary>9. Your new cube has 80 channels. What happens to the signal ranges?</summary>
They are not used: with fewer than <code>min_channels</code> = 100 channels the signal mask is switched off and chi-square covers the whole spectrum.
</details>
<details><summary>10. Are the widths in the <code>.pickle</code> files and in the table the same quantity?</summary>
No. The pickles hold the FWHM in channels, the table the velocity dispersion (FWHM / 2.355) in km/s.
</details>
