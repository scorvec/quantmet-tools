# Changelog

## 0.7.0 — 2026-12-31

### Added

- **`quantmet.strat`**: the polar vortex on a map. `vortex_shape` gives its centre, aspect ratio and area, `vortex_centres`
  the number of separate centres, and `vortex_state` whether it is centred, displaced, split or absent; either
  hemisphere, from height or potential vorticity.
- **`quantmet.tem.cap_omega`**: mean descent over the polar cap, Eulerian or residual, from the winds and heat flux on its
  edge alone; `log_pressure_w` converts omega to m/s.
- **`quantmet.conservation.aam_transport`**: the northward transport of angular momentum by the mean overturning, by the
  waves and by the net mass flux; `transport_into_bands` gives what it leaves in each latitude band, to stand beside the
  torques in `torque_budget`.

## 0.6.0 — 2026-12-30 (not on PyPI; part of 0.7.0)

### Added

- **`quantmet.eliassen`** (new): `secondary_circulation`, the overturning that keeps a zonal-mean vortex in thermal wind
  balance while a zonal force (E-P flux divergence, gravity-wave drag) or a heating acts on it, with the wind and
  temperature tendencies that remain. Downward control is its steady limit. `taper_to_poles` completes a masked force.
- **`quantmet.overturning`** (new): meridional and Walker mass streamfunctions; `hadley_cells` finds the two cells on
  either side of the rising branch (strength, core, edges) without mistaking a Ferrel cell for one; `walker_index` and
  `walker_ascent_lon`.
- **`quantmet.earth_rotation`** (new): `aam_to_lod`, the length-of-day change of an angular momentum change;
  `length_of_day` from daily UT1-UTC; `zonal_tides`, the IERS 2010 zonal tide model.
- **`quantmet.epflux.refractive_index`**: the quasi-geostrophic refractive index squared of planetary waves.
- **`quantmet.conservation`**: angular momentum and torques per unit area (`relative_aam_density`, `mass_aam_density`,
  `mountain_torque_density`, `friction_torque_density`), their sums over latitude bands (`band_integral`) and boxes
  such as one mountain range (`box_integral`), and `torque_budget`, the change of angular momentum against the torques.
- **`quantmet.stats.field_mean_test`**: t-tests of the time mean at every point of a map, with one lag-1 autocorrelation
  pooled over the field and the false discovery rate.
- **`quantmet.degdays.fit_month_means`**: a smooth daily cycle whose monthly averages match twelve monthly means.

## 0.5.0 — 2026-12-30 (not on PyPI; part of 0.7.0)

### Added

- **`quantmet.turbulence`** (new): `cat_indices`, clear-air turbulence indices in the layers between a model's pressure
  levels - vertical shear, deformation, TI1 and TI2, the Richardson number, shear production less stratification loss,
  Brown's index, the divergence-tendency (Ellrod-Knox) indices, the nonlinear balance residual, frontogenesis, the
  Lighthill-Ford source and the turbulent energy its waves release, and the steepness of waves launched by the terrain.
  `wave_steepness`, `terrain_height` and `roughness` are its parts.
- **`quantmet.mountain_wave`** (new): steady linear mountain waves over any profile of wind, stability and density (the
  Taylor-Goldstein equation, layer by layer), with the Scorer parameter; checked against Queney's closed form.
- **`quantmet.verify.mean_se`**: the squared error of an ensemble mean as an ensemble of another size would have it, for
  comparing ensembles of different size or scoring a small reforecast for a larger live ensemble.

## 0.4.6 — 2026-12-05

### Fixed

- **`quantmet.tc_detect`**: one NaN voided candidates far away from it. The summed-area table was a running sum of
  the raw field, so a NaN poisoned every box with a corner after it in both row and column (one masked cell at 55N, 5E
  removed three lows thousands of km away). The table now sums the finite pressures and a second table counts the
  non-finite cells; a candidate is voided only when its annulus (outer box minus inner box) holds one, as 0.4.3
  intended. The kernel also stops at `max_cands` inside a row (it could write past the output buffers when one row
  held more candidates than were left), and `detect_candidates` warns (`RuntimeWarning`) when the cap is reached.
  The kernel is rebuilt automatically.
- **`quantmet.epflux`** (`ep_flux`, `ensemble_ep_flux`, both `theta_p` profiles): static stability through ln theta
  in ln p (`tem.theta_p`), as `tem` and `pv` have used since 0.4.5. `np.gradient(theta, ln p) / p` gave 0.80 of the
  true value at 10 hPa on ECMWF's open-data levels (isothermal profile), which scales F_p there.
- **`quantmet.epflux.ensemble_ep_flux`**: the below-ground share is averaged over the members that carry `psfc`
  (its sum was divided by every member, and none was used when the first member had none). The docstring says the
  member-mean quadratics give approximately, not exactly, the mean of the per-member fluxes.
- **`quantmet.degdays.local_days`**: half- and quarter-hour time zones at sub-hourly steps. The local date and hour
  were cached per UTC hour, so at 30-minute steps half the samples of St John's (-3:30) fell on the wrong local day and
  Kolkata's local hours ran past 24. The UTC offset is now cached per 15 minutes and the local time is UTC + offset;
  whole-hour zones are unchanged.
- **`quantmet.verify.crps_gaussian`** and **`quantmet.degdays.expected_dd`**: a NaN sigma took the sigma = 0 branch
  (|y - mu|, or the degree days of mu). The degenerate branch is now only for sigma == 0; NaN in, NaN out.
- **`quantmet.thermo` column integrals** (`column_integral`, `precipitable_water`, `column_water`,
  `column_moist_static_energy`, `column_enthalpy`): a NaN surface pressure gave 0; it gives NaN.
- **`quantmet.wk_filter`**: `taper=0` (or a record shorter than 1 / taper) still halved the first and last samples;
  the taper now covers int(taper x length) samples at each end, none when that is 0.
- **`quantmet.stats.event_bootstrap`**: rows with a negative event id (-1, inactive in `label_events`) were averaged
  in and resampled as one more event; they are dropped.
- **`quantmet.tc.et_times`**: completion was reported without an onset; it is None when there is no onset (Evans &
  Hart 2003).
- **`quantmet.pv.ertel_pv`**: rows at +-90 deg read thousands of PVU (the zonal derivative divides by the clipped
  cos phi, the meridional one is one-sided), and the default smoothing spread that into the next row. Each pole row is
  now the zonal mean of the next row's PV, set before the smoothing.
- **`quantmet.qbo.zero_line`**: missing data has its own flag, 3 (`MISSING`); it shared flag 1 with "no westerlies".
  Flags 0-2 keep their meaning; `FOUND`, `NO_WESTERLIES`, `CENSORED` and `MISSING` are exported.
- **`quantmet.stats.acf_inflation`**: a series with no finite value gives NaN (it gave 1), and duplicate days in
  `times` raise `ValueError` (the later row silently replaced the earlier).

### Added

- **`quantmet.stats`**: `bh_cut` (the Benjamini-Hochberg threshold; `benjamini_hochberg` is now `p <= bh_cut`, the
  same mask); `block_bootstrap_indices` (circular or moving blocks, a block longer than the series clipped to it);
  `ar1_neff` (Bretherton et al. 1999 effective sample size for a correlation or variance, or the AR(1) form for a
  mean) and `ttest_neff` (one- and two-sample t-tests on it); `sign_test` (with a rule for zeros) and `sign_test_k`
  (the agreement count a given n needs); `welch_satterthwaite` (t, df, p; NaN where df is undefined, never p = 1).
  `auc` documents its NaN for a single class.
- **`quantmet.verify`**: `rps`, the ranked probability score (cumulative, unnormalised; the docstring gives the
  K - 1 normalisation), and `skill_bootstrap`, a skill score 1 - mean(score) / mean(ref) with a block-bootstrap
  percentile interval and two-sided p.
- **`quantmet.degdays`**: `noleap_doy` (365-day calendar, 29 Feb on 28 Feb's slot) and a `base=0|1` argument for it
  and `doy366` (default 0, unchanged); `sel_doy`, cyclic day-of-year windows; `harmonic_design` and `fit_harmonics`
  (mean + harmonics + optional trend on the 366, no-leap or 365.25-day calendar, NaN skipped per series), whose
  `HarmonicFit.evaluate` rebuilds the cycle on any dates.
- **`quantmet.strat`** (new): `ssw_cp07`, major sudden stratospheric warmings by Charlton & Polvani (2007) - onset
  after westerlies inside the season, 20 westerly days between events, the final-warming test (10 westerly days by 30
  April) - with `truncated="drop"|"keep"` for onsets whose return test the end of the record cuts off.
- **`quantmet.mjo`** (new): `rmm_project`, the RMM-style projection of normalised, meridionally averaged OLR, u850
  and u200 anomalies onto caller-supplied EOFs, and `rmm_phase`, Wheeler-Hendon phases 1-8 with half-open octants
  decided by exact comparisons and 0 (or NaN) below an amplitude threshold.
- **`quantmet.grid`** (new): `box_mean` (longitude wrap across 0 or the date line on any longitude convention,
  closed or east-open bounds, NaN skipped with renormalised weights), `cap_mean` (either hemisphere), `lat_weights`
  (cos latitude or exact cell area from edges) and `regular_lat_edges`.
- **`quantmet.pv`**: `ertel_pv` takes `f` (e.g. from the true latitude of a rotated-pole grid) and `periodic=False`
  for limited-area grids; `ertel_pv_xy` computes Ertel PV on a conformal map projection from the grid spacing, map
  factor and Coriolis parameter.
- **`quantmet.conservation`**: every global integral takes optional `lat_bounds` (latitude cell edges) for exact
  cell areas on irregular latitudes; without it the results are bit-identical to 0.4.5.

### Changed

- Python 3.13 is declared in the classifiers and the README (CI already tested it); the sdist includes `tests/`.

### Results that move for existing callers

- `epflux`: F_p and the force wherever the levels are widely spaced (above all the top level).
- `pv.ertel_pv`: rows at +-90 deg, and with `smooth=True` the row next to each pole; nothing else.
- `qbo.zero_line`: profiles with missing data return flag 3 instead of 1 (the index stays NaN).
- `stats.acf_inflation`: only all-NaN series (NaN instead of 1) and duplicate days (an error).
- `stats.event_bootstrap`: only when `events` holds negative ids.
- `wk_filter`: records shorter than 1 / taper (20 samples at the default 0.05) are no longer tapered.
- `tc.et_times`, `degdays.local_days` (half- and quarter-hour zones), `crps_gaussian` / `expected_dd` (NaN sigma),
  the column integrals (NaN ps), `tc_detect` (fields with NaN, or more candidates than `max_cands`): as listed above.
- Unchanged: `stats.benjamini_hochberg`, `fdr_adjust`, `prais_winsten`, `segment_starts`, `residualize`,
  `partial_corr_test`; `degdays.doy366`; `pv.on_isentrope`, `pv.dynamic_tropopause` (for the same PV input; PV from
  `ertel_pv` on a grid with pole rows differs there); `waf.tn01_flux`; `verify.crps_fair`; `conservation` without
  `lat_bounds`.

## 0.4.5 — 2026-11-16

### Fixed

- **Static stability in `tem.tem_terms`, `tem.residual_streamfunction` and `pv.ertel_pv`**: d theta/dp is now taken
  through ln theta in ln p (`tem.theta_p`). `np.gradient(theta, p)` is badly off on widely spaced levels: for an
  isothermal 220 K profile on ECMWF's open-data levels it gave 0.32 of the true value at 10 hPa and 1.70 at 50 hPa,
  which carries into the eddy streamfunction, the residual circulation and the potential vorticity.

## 0.4.4 — 2026-10-28

### Changed

- **Distribution name**: the package is published on PyPI as `quantmet-tools`, the repository's name
  (`quantmet` is too close to an existing project's name for PyPI). The import name is still `quantmet`:
  `pip install quantmet-tools`, then `import quantmet`. The package code is unchanged.

## 0.4.3 — 2026-10-17

### Fixed

- **`quantmet.tc_detect`**: a non-finite sea-level pressure is never a candidate, and a NaN anywhere in a candidate's
  annulus voids it. Before, both comparisons let NaN through, so one masked cell made every point within the ring
  radius a "candidate" (a 5 x 5 NaN block on a flat 1-degree field returned the 4,096-candidate cap). The kernel is
  rebuilt automatically (its cache name hashes the C source).
- **`quantmet.tem`** (`tem_terms`, `residual_streamfunction`): the static-stability floor now treats a neutral or
  unstable layer as marginally stable (th_p <= -1e-7 K/Pa), as `quantmet.epflux` does; before, a positive th_p
  passed through and flipped the sign of psi_e there. No change where theta decreases with pressure.

### Changed

- **One set of physical constants** (`quantmet.constants`) in every module. Omega was 7.292e-5 (epflux, tem,
  wk_filter), 7.2921e-5 (pv) and 7.292115e-5 (constants, conservation); kappa 0.2854 (epflux) and 0.2857 (tem, pv);
  g 9.81 (wk_filter); Gill's beta 2.28e-11 against 2 Omega / a = 2.289e-11. Effects are at the 0.1 % level or
  below (the E-P flux uses kappa through theta' / theta_p, whose ratio barely depends on it); Gill's deformation
  radius shrinks 0.2 %.
- **`quantmet.tc_detect`** raises a `RuntimeError` naming the missing compiler (and the `CC` variable) when the
  kernel cannot be built, instead of a bare `FileNotFoundError`.
- **`quantmet.tc.recurvature`** docstring states what the code returns: the last point without eastward motion
  before the motion first reaches `east`, for a track that moved westward earlier.
- **CI** tests Python 3.13 as well.

## Unreleased infrastructure (now part of 0.4.3)

Project infrastructure only; the package code is unchanged.

- **Documentation site** at [scorvec.com/quantmet-tools](https://scorvec.com/quantmet-tools/) (MkDocs, built strictly
  and deployed from `main` by `docs.yml`): the overview, quick starts, numerical notes and install sections of the
  README, and one API page per module with every docstring shown exactly as written. `pip install -e ".[docs]"`
  installs the tools.
- **PyPI**: `release.yml` builds the sdist and wheel on every change, checks them (`twine check --strict`, an import
  of the installed wheel in a clean environment) and publishes a GitHub release to PyPI by Trusted Publishing; the
  release tag must match `quantmet.__version__`.
- **Packaging metadata**: SPDX license expression (`license = "MIT"`, setuptools >= 77), supported-Python and audience
  classifiers, documentation and issue-tracker URLs; the sdist also carries the changelog and `CITATION.cff`.
- **`CITATION.cff`**, a security policy (`SECURITY.md`), a `pre-commit` configuration running the CI ruff checks, and
  Dependabot for the workflow actions and the Python dependencies.

## 0.4.2 — 2026-10-15

### Leap years

- **`quantmet.waf.lowpass_anomaly`** calls `clim` with the 1-based day on the 366-slot calendar
  (`quantmet.degdays.doy366` + 1: 29 Feb = 60, 1 March = 61 in every year). It used the plain day of the year, so in
  a common year every day from 1 March was read from the climatology slot of the day before. Climatologies indexed
  by the plain day of the year must be rebuilt on the 366-slot calendar.
- **`quantmet.degdays.doy366`** docstring: how to fill slot 59 (29 Feb) and the cyclic phase on 366 slots.
- **Tests:** 7 new (179 in all): `doy366` over 1896–2104 (one calendar day per slot, the century rule) and on
  sub-daily, pre-1970 and Python dates; local days through 29 Feb; `lowpass_anomaly` on a 366-slot climatology in a
  common and a leap year; calendar-day lags of `acf_inflation`, the window of `paired` and the same-valid-time pairs
  of `cycle_offset` across 29 Feb.

### Maintenance (no numerical change)

- **`quantmet.tc_detect`**: the compiled kernel is cached with `functools.cache` (tests reset it with
  `tc_detect._lib.cache_clear()`), and the shared library is named `.so` on every platform but Windows (`.dll`).
- **Rounding**: `int(np.rint(x))` where values may be NumPy scalars (`ensemble.cycle_offset`, `tc.phase_series`);
  `np.rint` rounds half to even exactly like `round`.
- **Code style**: ruff lint and format (configuration in `pyproject.toml`), checked in CI.
- **Docs**: README install notes without platform specifics; the full MIT license text.

## 0.4.1 — 2026-10-12

### `quantmet.waf`: one truncated-divergence method on every grid (#1)

- **The inconsistency.** With `div_lmax`, `tn01_flux` on a closed grid (the 360° column repeated, e.g. the extended
  Driscoll–Healy grids of `quantmet.helmholtz`) set the masked cells' divergence to zero before the spectral
  truncation; on an open grid it truncated the divergence as computed. Both zero-fill the masked flux, so the step at
  the mask edge is the same. Its centred difference lands half in the first masked cell and half in the first valid
  one, and only the closed path dropped the masked half. `wx`, `wy` and the mask were identical, but the truncated
  divergence was not: 8.5 % rms and 11–25 % of the maximum apart on real 250 hPa AIFS-ENS input (leads 0–10 d,
  20–80°), and 37 % rms on a synthetic field with large mask edges.
- **New `div_method` keyword**, one implementation for both layouts:
  - `"zero"` (default): the 0.4.0 closed-grid behaviour, reproduced bit for bit;
  - `"as_computed"`: the 0.4.0 open-grid behaviour, reproduced bit for bit;
  - `"taper"`: the flux is ramped to zero with a cos² weight over `taper_deg` (default 5°) of great-circle distance
    from the mask (`mask_taper`), its divergence is taken spectrally (`sh_divergence`), then masked.

  **Open-grid results change** unless `div_method="as_computed"` is passed. Without `div_lmax` nothing changes.
- **How the default was chosen.** `tests/test_waf_divergence.py` (run it as a script for the table). Setup: extended
  DH2 grid at 1.41°, T15, 20 paired realisations. Values are medians of the relative rms in the valid cells.

  | case | zero | as_computed | taper 5° |
  |---|---|---|---|
  | (a) known divergence, W = ∇χ + k×∇ψ (T12): error | **0.241** | 0.307 | 0.348 |
  | (a′) divergence concentrated inside the masked caps: error | **0.469** | 0.680 | 0.713 |
  | (b) divergence-free W = k×∇ψ: spurious divergence | **0.085** | 0.163 | 0.183 |
  | (c) real TN01 flux, westerlies falling to zero across a band, rim wind direction ±1.5 m/s: leakage | 0.055 | 0.039 | **0.012** |
  | (c′) the same around a weak-wind cap | 0.007 | 0.005 | **0.002** |

  - `"zero"` was best in every realisation of (a), (a′) and (b).
  - `"taper"` was worst there, and worse the wider the ramp (2° → 8°): it keeps the whole edge term W·∇w, now inside
    the valid ramp. It was best in (c), where all three stay at a few % of the signal.
  - With rougher (T30) fields, (a) ties between zero and as_computed (0.35 vs 0.34), while (b) still halves.
  - A realistic check used the live 250 hPa flux, evaluated everywhere, as the known field, scored on the real mask
    over 11 leads:
    - (a): 0.164 / 0.190 / 0.245;
    - (b), on its rotational part: 0.060 / 0.118 / 0.146;
    - zero was best at every lead;
    - (c) on the real basic state: 0.033 / 0.031 / 0.027.
- **New helpers.**
  - `sh_divergence`: divergence on a Driscoll–Healy grid from the weak form D_lm = −(1/4π)∮ W·∇Y_lm dΩ, so the flux
    is not differenced; exact to round-off for band-limited fields; leading dimensions allowed.
  - `mask_taper`: cos² edge weight from the great-circle distance to the mask (scipy KD-tree; the last mask is
    cached).
  - `masked_divergence`: the divergence stage for any masked flux.
  - `DIV_METHODS` and `TAPER_DEG`.
- **`sh_truncate`** accepts leading dimensions, and an extended grid with only the −90° row or only the 360° column
  (0.4.0 misread both).
- **Docs.** The horizontal TN01 flux is homogeneous of degree zero in (U, V): its magnitude does not grow as |U| → 0,
  but its direction becomes ill-conditioned (a ±1.5 m/s wind error turns it by ~27° at 3 m/s).
- **Tests:** 9 new (172 in all).

## 0.4.0 — 2026-10-12

### New modules
- `quantmet.verify` — forecast verification: `crps_ensemble` (weighted empirical CRPS, O(m log m)), `crps_fair`
  (Ferro 2014; unbiased at any ensemble size; member `weights` and `groups` for a weighted multi-model mixture, with
  the within-model correction W_k²/(W_k² − Σw²) and one-member groups as point masses), `crps_gaussian` (closed form,
  EMOS), `ranks` / `rank_histogram` / `pit` (ties spread uniformly, seedable), `brier_score`, `brier_decomposition`
  (reliability, resolution, uncertainty plus the Stephenson et al. 2008 within-bin terms, so the identity is exact),
  `reliability_curve`, `diebold_mariano` (Newey–West Bartlett HAC after AR(1) prewhitening, Andrews 1991 bandwidth,
  ≥ h − 1 lags, Harvey–Leybourne–Newbold correction with t(n − 1) p-values; size 5–6 % at a nominal 5 % on
  persistent equal-skill losses, where the naive test rejects 35 %), and `paired`, which aligns two dated series on
  the dates both legs have and returns the day count with the window it was meant to cover.
- `quantmet.thermo` — moist thermodynamics on SI inputs (K, Pa, kg/kg, RH in %): saturation vapour pressure over
  water and ice (Magnus with Alduchov–Eskridge 1996 coefficients, Bolton 1980, Murphy–Koop 2005), dewpoint / frost
  point, the full set of pressure-aware RH ↔ dewpoint ↔ specific humidity ↔ mixing ratio conversions, saturation
  mixing ratio and specific humidity, dewpoint depression, vapour pressure deficit, Kirchhoff latent heats;
  potential temperature (dry, or the exact moist Poisson exponent), Exner, virtual and virtual potential temperature,
  density temperature with condensate, air density, equivalent temperature, θ_e (Bolton eq. 39 pseudo-adiabatic and
  Emanuel's reversible form), saturation θ_e, θ_l (Betts 1973), θ_il (Tripoli & Cotton 1981), θ_w (Davies-Jones 2008);
  Stull (2011) wet bulb with its validity mask and the psychrometric (isobaric) wet bulb at any pressure; the exact
  LCL (Romps 2017, reproducing his published value) and Bolton's; dry and moist static energy, specific enthalpy with
  a stated reference state, the pseudo-adiabatic lapse rate and an RK4 pseudo-adiabat; column integrals 0 → p_s on
  pressure or model levels (precipitable water, column vapour / liquid / ice, column MSE, column enthalpy) with
  below-ground levels ignored; ln p-mean layer temperature and hypsometric thickness; the NWS heat index (simple
  formula first, Rothfusz with both adjustments only above 80 °F, tested against the NWS chart) and the NWS 2001
  wind chill (tested against the NWS chart); °C/°F/K and m/s–kt–mph helpers.
- `quantmet.degdays` — `midpoint_dd`, `integral_dd` (sample mean, or the exact integral of the piecewise-linear
  curve), `degree_hours` by time-of-day block, `dd_from_extremes` (daily extremes plus a normalised diurnal shape),
  `expected_dd` (Gaussian temperature, Thom 1954), `weighted_dd` (kink per location, then weight; strict about
  missing locations), `local_days` / `day_length_hours` (DST-safe local calendar days from UTC data via zoneinfo,
  incomplete days dropped), `doy366` (29 Feb in its own slot) and `fit_balance_points` (two-hinge change-point fit
  of load on temperature with optional extra regressors, batched over the hinge grid).
- `quantmet.constants` — one SI constant set (R_d 287.04, R_v 461.5, c_pd 1004.7, c_pv 1846, c_l 4218, c_i 2106,
  L_v0 2.501e6, L_f0 3.337e5, g 9.80665, ε = R_d/R_v), used by `thermo`; older modules keep their own constants.

### Packaging
- Version 0.4.0; description and keywords cover the new modules. No new dependencies (`zoneinfo` is standard
  library; Windows needs the `tzdata` package for the time-zone database).

## 0.3.1 — 2026-10-12

Bug fixes (all four reproduced, each now pinned by a test that fails on 0.3.0):

- `quantmet.conservation.column_energy` — the `total` was ∫(c_pT + Φ + Lq) dp/g, which counts the pressure work
  twice (∫Φ dp/g = Φ_s p_s/g + ∫R T dp/g): a hydrostatic isothermal column (250 K, p_s = 1000 hPa) gave
  3.286e9 J/m² against the true 2.561e9 (+28 %). `total` is now the total energy I + P + LH + K: with the new `phis`
  argument (surface geopotential) ∫(c_pT + Lq + k) dp/g + Φ_s p_s/g (Trenberth 1997; exact for that column), without
  it ∫(c_vT + Φ + Lq + k) dp/g (Peixoto & Oort 1992; the same for a hydrostatic column, −0.26 % there from the
  top layer's log-singular Φ). New components `cvT` and `PhiS`; `cpT`, `Phi`, `Lq`, `KE` unchanged. New constants
  `RD`, `CV`.
- `quantmet.dct_spectra.ke_spectrum` — wavelengths were labelled one wavenumber too long and the longest bin was
  dropped: exact DCT modes of 192, 96, 48 and 24 km came out at 256, 109.7, 51.2 and 24.8 km. Now
  `wavelengths = res_km * min(shape) / k` for k = 1 … n and every bin is returned (one more than before), so
  slopes, `effective_resolution` and `fidelity_resolution` change. The docstring now says the method assumes one
  grid spacing in both directions.
- `quantmet.helmholtz` — interpolation to the Gauss–Legendre grid had no longitude wrap, so on 1.5° and 2.5° grids at
  lmax = 120 (and `quantmet.tc.irrotational_on_grid` at 2.5°, lmax = 106) every GLQ column past the last input
  longitude was NaN and χ / ψ came out 100 % NaN. The input is now padded with a column at lon ± 360 and, if the grid
  stops short of the poles, with pole rows (zonal wavenumber 1 of the nearest row, the only part of a wind component
  that survives at a pole); repeated 360° columns are dropped. Longitude derivatives (divergence, vorticity,
  `irrotational_wind`, `nondivergent_wind`) are periodic centred differences on global grids instead of
  np.gradient's one-sided ones at the seam (seam-column error in u_χ 0.012 → 0.002 m/s on the test field).
- `quantmet.tc_detect` (C kernel) — the ring test was centred one column WEST of the candidate (the summed-area table
  is built on a padded field whose column j + ring_px + 1 holds source column j, but the boxes started at j): on a
  background gradient the depth was off by one column's worth of it. Boxes now start at j + 1. The kernel source
  hash changes, so the cached library is rebuilt on first use. Latitude and longitude spacings may now differ (ring,
  local-minimum and wind windows are converted with dlat for rows and dlon for columns; the kernel takes separate
  row/column half-widths).

Other changes:

- `quantmet.epflux.ep_flux` accepts leading axes, (..., plev, lat, lon) → (..., plev, lat), one flux per member (0.3.0
  raised); `below_ground_share` takes (..., lat, lon). The module docstring now says the static stability is the
  zonal-mean profile by default (it still said global-mean).
- `quantmet.tc_detect` docstrings: candidates are local minima with no LOWER neighbour (ties count), not strict
  minima; the annulus is square in degrees.
- `__version__` is the single source of the version (pyproject reads it); 0.3.0 shipped with `__version__ = "0.2.0"`.
- `examples/aifs_spectral_fidelity` — rerun with the fixed spectra (table, figure and npz regenerated; the 0.3.0
  numbers are listed there), a caveat that one res_km (21.3 km, dx at 40°N) was used for a 0.25° box whose dy is
  27.8 km, and fetching from ECMWF's Google Cloud mirror (`source="google"`, one parameter per request).
- README: the "runs in production daily" and "every module tested" claims made accurate (tests for `dct_spectra`
  added); column-energy numerical note.

## 0.3.0 — 2026-10-02

### New modules
- `quantmet.pv` — Ertel PV on pressure levels (`ertel_pv`), the dynamic tropopause (`dynamic_tropopause`: upward
  search, interpolation in PV, top-level fill where the column never reaches the threshold) and isentropic PV
  (`on_isentrope`).
- `quantmet.packets` — Rossby wave-packet envelope (`packet_envelope`, Zimin et al. 2003) and `band_mean`.
- `quantmet.tc` — ECMWF tropical-cyclone track BUFR decoding for every ensemble member (`decode_tracks`; control =
  member 0, deterministic subset excluded), `recurvature`, the outflow-jet metric (`irrotational_on_grid`,
  `pv_advection`, `outflow_index`; Archambault et al. 2013), Hart (2003) phase space (`hart_parameters`,
  `phase_series`) and Evans & Hart (2003) ET timing (`et_times`); helpers `at`, `within`, `great_circle_km`.
- `quantmet.ensemble` — ensemble `sensitivity` (Torn & Hakim) and `group_composite` with FDR masking (via
  `quantmet.stats`), and `cycle_offset`, a no-lookahead estimator of systematic 00Z/12Z cycle offsets.
- `quantmet.conservation` — dry-air mass, implied evaporation, column total energy, relative and mass AAM, mountain
  and friction torques, with exact 0 → p_s pressure-level integration and hemispheric splits.

### Changed
- `quantmet.epflux` — static stability from the ZONAL-MEAN theta by default (`theta_p="global"` restores the
  earlier global profile); vertical derivatives in ln p on the actual levels; below-ground masking (`psfc`,
  `bg_frac`, `below_ground_share`; members may pass `(u, v, t, psfc)`); NaN-aware latitude smoothing
  (`smooth_deg`). Existing calls keep working; their numbers change through the new default stability and the
  ln-p derivative.

### Packaging
- `tc` and `all` extras; version 0.3.0.

## 0.2.0 — 2026-09-28

### New modules
- `quantmet.tem` — transformed-Eulerian-mean diagnostics on pressure levels:
  `cospectrum` / `eddy_covariances` (by zonal wavenumber, Nyquist term not
  doubled), `tem_terms` (fhat, v\*, ω\*, full primitive-equation E–P flux and
  its divergence, total and by wave group), `residual_streamfunction`,
  `residual_velocities`, `downward_control`, `fill_tropics`, `upwelling_w`,
  `eddy_heat_flux` (by wavenumber, band mean, poleward-positive).
- `quantmet.waf` — Takaya–Nakamura (2001) wave-activity flux on the sphere
  (`tn01_flux`) and on a Cartesian grid (`tn01_flux_cartesian`), the
  per-member ensemble mean with sign agreement (`ensemble_tn01_flux`),
  `lead_smooth`, `lowpass_anomaly` (low-passed basic state),
  `streamfunction_anomaly` (via `quantmet.helmholtz`) and `sh_truncate`.
  Periodic longitude differences; the cross term uses the plain mixed angle
  derivative of TN01 eq. 38 (no metric term). Masking thresholds are
  arguments.
- `quantmet.gill` — Gill (1980) model by sparse direct solve with c, β, ε,
  sponge and smoothing exposed; `heating_from_ssta` (total-SST threshold),
  `column_heating` and `heating_from_precip` (latent heat, 28.9 W/m² per
  mm/day, documented first-baroclinic projection), `rossby_decay_rate`
  (exact damped n = 1 root), `to_dimensional`, `band_mean`.
- `quantmet.qbo` — `zero_line`, the QBO zero-wind-line index with the dip
  rule, censoring and hemispheric mirroring.
- `quantmet.stats` — `fdr_adjust` / `benjamini_hochberg` (NaN-aware),
  `prais_winsten` (AR(1) GLS with segment breaks) and `segment_starts`,
  `acf_inflation` (Bartlett window, optional daily grid), `label_events` and
  `event_bootstrap`, `partial_corr_test` (Freedman–Lane permutation,
  bootstrap CI, F test), `compare_r`, `auc`.

### Changed
- `quantmet.epflux`: new `charney_drazin_uc` and `charney_drazin_excess`
  (latitude-only smoothing, leading member/lead axes carried through).
  Provenance link updated to stratosphere.html.
- `quantmet.wk_filter`: `(time, ..., lon)` input with any number of middle
  dimensions; custom bands as dicts (ER bounds solved for any wavenumber
  range); `pad_end` / `ramp` soft landing at the end of the record; `dt` for
  sub-daily sampling; new `wave_mask`. Two-dimensional results are
  bit-identical to 0.1.0. The time-Nyquist row is never kept.
- `quantmet.tc_detect`: the 0.1.0 wrapper called a `detect` symbol the C
  kernel does not define (the kernel exports `detect_step`), so
  `detect_candidates` failed on first use; it now binds `detect_step` with
  explicit argtypes and exposes its search band, pressure ceiling, local-min
  window and optional wind maximum. The library is built into a per-user
  cache directory with the platform's shared-library suffix, named by a
  hash of the C source, and renamed into place atomically.
- `quantmet.helmholtz`: docstring documents the accuracy (∝ lmax^-1.7) and
  the extended output grid.
- `import quantmet` exposes `__version__` and imports nothing else.

### Packaging
- `[build-system]`, version 0.2.0, license/authors/URLs, package data for
  `tc_detect.c`, extras `helmholtz` and `waf` (pyshtools + xarray) and `test`.
- pytest suite in `tests/` (analytic cases throughout) and a GitHub Actions
  workflow: Python 3.10–3.12 with core dependencies only, plus a job with
  the extras.
- Committed `__pycache__` removed; `.gitignore` added.

## 0.1.0

- `dct_spectra`, `helmholtz`, `wk_filter`, `tc_detect`; `epflux` added later.
