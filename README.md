# Resolution limits of onset order in prediagnostic EBV serology (MS): simulation and re-analysis code

**Status: exploratory, not peer reviewed.** Simulation studies with uncalibrated parts, plus an approximate re-analysis of data reconstructed from published figures. Nothing here is a claim about MS biology or about the truth or falsity of any published sequence of antibody changes.

## Question
Prediagnostic nested case-control studies (e.g. Grut et al., *Brain* 2026, DOI 10.1093/brain/awag283; Jons et al., *JNNP* 2024, DOI 10.1136/jnnp-2023-331868) report when each marker first differs significantly between cases and controls (Loess of within-set log2 ratios). How much of the resulting *order* can the design and the estimator resolve?

## Main results (see `results/`)
| Analysis | Result |
|---|---|
| Pure null, 1000 studies, 6 markers, 981 sets | Pointwise 95% bands: spurious window of >= 2 y in 22-24% of markers; simultaneous (sup-t) bands: 1.4-4.0%; any-length window 5.2-5.6% (`null_false_window_rates_1000studies.csv`) |
| Reconstruction from Figure S2 (vector scatter plots), local-quadratic Loess, span 0.75 (assumed) | Windows for VCA IgG, VCA IgM, EA-D, EBNA1, ANO2 persist under simultaneous bands; ZEBRA does not; sNfL not reproduced (`loess_windows_local_quadratic_span0.75.csv`) |
| Cascade vs common onset (illustrative) | Same median first-significant lead, different spread and detection rate; heterogeneous cascade vs common onset AUC 0.66 (`bootstrap_auc.csv`) |
| Joint hinge onset model, 5 markers, n = 757 sets | Separate onsets not distinguishable from a shared onset; BIC favoured separate onsets in 0/1000 simulations even when truth was a cascade. EBNA1/ANO2 onset gap of ~9 y: power ~68% at 3000 sets, ~96% at 6000 (`onset_resolvability_power_1000sims.csv`) |

## Layout
- `code/ebv_band_sim.py`: null simulator, Loess weights, pointwise and sup-t simultaneous bands.
- `code/run_null_false_windows.py`: false-window rates under the null.
- `code/ebv_illustrative_scenarios.py`, `code/make_two_panel_figure.py`: cascade vs common-onset illustration and figure.
- `code/ebv_bootstrap_multiverse.py`, `code/ebv_bootstrap_hetero_cascade.py`, `code/summarize_bootstrap.py`: bootstrap of first-significant-lead; AUC summaries.
- `code/reconstruct_and_analyze.py`: extracts person-level points from the vector Figure S2 of the *Brain* supplement, pairs controls with case sets, runs Loess windows, correlations and the joint hinge onset model.
- `code/power_1000_sims.py`: power analysis for resolving onset gaps (needs `results_raw/power_inputs.npz`, written by `reconstruct_and_analyze.py`).
- `docs/band_definition_and_protocol.md`: exact band definitions and parameters.

## Reproduce
```
pip install -r requirements.txt
python code/run_null_false_windows.py                 # ~30 s
python code/make_two_panel_figure.py                  # ~20 s
python code/ebv_bootstrap_multiverse.py               # ~6 min on 2 cores, writes results_raw/boot_*.pkl
python code/ebv_bootstrap_hetero_cascade.py           # ~1 min
python code/summarize_bootstrap.py
python code/reconstruct_and_analyze.py --pdf <Brain supplementary PDF> --out results_raw   # ~20 s
python code/power_1000_sims.py                        # ~1 min on 2 cores
```
The master seed is 20261224 (`ebv_band_sim.SEED`); studies use `SeedSequence(seed).spawn(n)`.

## Data provenance and caveats
- The supplementary PDF is **not** redistributed here; download it from the *Brain* article page. Per-person reconstructed tables are written locally to `results_raw/` and are git-ignored on purpose: they are approximate (points above the y-axis range are absent, sets with near-identical lead times are merged, Loess span and CI method of the original paper are not reported, so local-quadratic span 0.75 was assumed).
- Simulated effect sizes are in units of noise SD (illustrative scenarios) or calibrated to reconstructed data (joint model). The hinge shape, normal noise and BIC on a quasi-likelihood are modelling assumptions. No kinetics, assay detection limits, informative sampling or infection-age distribution are modelled yet.
- The sNfL window was not reproduced in the reconstruction; this may reflect reconstruction error (two assay kits, within-set ratios).

## Methods known from the literature
Simultaneous (sup-t) bands, bootstrap for Loess intervals and event-based disease progression models are established. The contribution here is limited to their application to prediagnostic serology designs and to the resolution (power) analysis. Novelty has not been established beyond a limited search.

## Summary in Persian
این مخزن شبیه‌سازی‌ها و بازتحلیل اکتشافی دربارهٔ این است که طراحی‌های تک‌نمونه‌ای پیش‌تشخیص چه مقدار از «ترتیب شروع» نشانگرهای EBV در MS را می‌توانند تفکیک کنند. داده‌های بازسازی‌شده از شکل‌های مقاله تقریبی‌اند و عمداً در مخزن نیستند.

## License and contact
Code: MIT (see `LICENSE`). Contact: [Fatemeh Samadi, Fars Province Multiple Sclerosis Aid Society, Shiraz, Iran, fatemeh.samadi.research@gmail.com]. Please report reconstruction errors or corrections.
