"""Summarise bootstrap pickles from ebv_bootstrap_multiverse.py / ebv_bootstrap_hetero_cascade.py (results_raw/boot_*.pkl)."""
import glob, os, pickle, numpy as np, pandas as pd
def score(o):
    orig, det, iqr = o
    return (np.nanmean(iqr[2:]) if not np.isnan(iqr[2:]).all() else 0.0) + 10 * (1 - det[3])
def auc(a, b):
    a = np.array(a); b = np.array(b); return float(np.mean((b[:, None] > a[None, :]) + 0.5 * (b[:, None] == a[None, :])))
D = {}
for f in glob.glob("results_raw/boot_*.pkl"):
    name, span = os.path.basename(f)[5:-4].rsplit("_", 1); D[(name, float(span))] = pickle.load(open(f, "rb"))
rows = []
for (n, sp), v in sorted(D.items()):
    o = np.array([x[0] for x in v]); det = np.array([x[1] for x in v]); iqr = np.array([x[2] for x in v])
    rows.append(dict(span=sp, scenario=n, med_lead=np.round(np.nanmedian(o, 0), 1).tolist(), across_det=np.round((~np.isnan(o)).mean(0), 2).tolist(), boot_IQR=np.round(np.nanmedian(iqr, 0), 1).tolist(), boot_det=np.round(det.mean(0), 2).tolist(), mean_score=round(float(np.mean([score(x) for x in v])), 2)))
os.makedirs("results", exist_ok=True); pd.DataFrame(rows).to_csv("results/bootstrap_summary.csv", index=False)
pairs = [("A_cascade_a0.9", "B_common_tuned"), ("C_cascade_a0.6", "D_common_untuned"), ("E1_cascade_hetero_T24-8", "B_common_tuned"), ("E2_cascade_hetero_T24-18", "B_common_tuned"), ("A_cascade_a0.9", "B_common_tuned")]
res = []
for sp in (0.3, 0.5, 0.75):
    for a, b in pairs:
        if (a, sp) in D and (b, sp) in D: res.append(dict(span=sp, pair=f"{a} vs {b}", AUC=round(auc([score(x) for x in D[(a, sp)]], [score(x) for x in D[(b, sp)]]), 3)))
pd.DataFrame(res).drop_duplicates().to_csv("results/bootstrap_auc.csv", index=False); print(pd.DataFrame(res).drop_duplicates().to_string())
