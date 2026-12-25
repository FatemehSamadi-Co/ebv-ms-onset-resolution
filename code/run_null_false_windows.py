"""Pure-null false-window rates (S0): 1000 studies per span, seed 20261224, pointwise vs simultaneous bands."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebv_band_sim as S
rows = []
for span in (0.3, 0.5, 0.75):
    fl = [S.one_study(np.random.default_rng(s), span) for s in np.random.SeedSequence(S.SEED).spawn(1000)]
    r = S.summarize(fl); crit = float(np.mean([f["crit"] for f in fl]))
    for band in ("pointwise", "simultaneous"):
        d = r[band]; rows.append(dict(span=span, band=band, marker_any=d["marker_any"], marker_2y=d["marker_2y"], study_any_of6=d["study_any_of6"], study_ge2_markers=d["study_ge2_markers"], first_lead_median=d["first_lead_median"], mean_sup_crit=crit))
os.makedirs("results", exist_ok=True); pd.DataFrame(rows).to_csv("results/null_false_window_rates_1000studies.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string())
