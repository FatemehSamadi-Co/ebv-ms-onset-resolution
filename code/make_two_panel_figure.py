"""Two-panel illustrative figure: cascade vs common onset (simultaneous bands, span 0.5, 1000 studies, seed 20261224 + 1)."""
import os, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebv_band_sim as S, ebv_illustrative_scenarios as C
S.N_MARKERS = 4
AMPS = np.array([0.9, 0.421, 0.291, 0.17]); C.AMPS = AMPS
def run(eff, n=1000, span=0.5):
    fi = []; ex = None
    for k, s in enumerate(np.random.SeedSequence(S.SEED + 1).spawn(n)):
        r = S.one_study(np.random.default_rng(s), span, effect=eff)
        fi.append([C.first_lead(r["simultaneous"][:, m], r["fit"][:, m]) for m in range(4)])
        if k == 0: ex = r
    return np.array(fi), ex
fiA, exA = run(C.eff_cascade); fiB, exB = run(C.eff_common)
cols = ["#1f77b4", "#d95f02", "#1b9e77", "#7570b3"]; names = ["Marker 1", "Marker 2", "Marker 3", "Marker 4"]; xg = np.linspace(0, 30, 300)
fig, ax = plt.subplots(3, 2, figsize=(11, 10.5))
for c, (eff, ex, fi, ttl) in enumerate([(C.eff_cascade, exA, fiA, "A. Sequential cascade"), (C.eff_common, exB, fiB, "B. No sequence (common onset)")]):
    E = eff(xg)
    for m in range(4): ax[0, c].plot(xg, E[:, m], color=cols[m], lw=2, label=names[m])
    ax[0, c].set_title(ttl); ax[0, c].set_ylabel("True log2 difference"); ax[0, c].invert_xaxis(); ax[0, c].set_xlabel("Years before onset")
    for m in range(4):
        f = ex["fit"][:, m]; s = ex["se"][:, m] * ex["crit"]
        ax[1, c].plot(S.GRID, f, color=cols[m]); ax[1, c].fill_between(S.GRID, f - s, f + s, color=cols[m], alpha=.15)
        v = C.first_lead(ex["simultaneous"][:, m], f)
        if not np.isnan(v): ax[1, c].plot([v], [0], "v", color=cols[m], ms=9)
        w = fi[:, m][~np.isnan(fi[:, m])]
        ax[2, c].errorbar(np.median(w), m, xerr=[[np.median(w) - np.percentile(w, 25)], [np.percentile(w, 75) - np.median(w)]], fmt="o", color=cols[m], capsize=4)
    ax[1, c].axhline(0, color="k", lw=.6); ax[1, c].invert_xaxis(); ax[1, c].set_ylabel("Estimated Loess log2 ratio (simultaneous band)"); ax[1, c].set_xlabel("Years before onset")
    ax[2, c].set_yticks(range(4)); ax[2, c].set_yticklabels(names); ax[2, c].invert_yaxis(); ax[2, c].set_xlim(26, 2); ax[2, c].set_xlabel("First significant lead, median and IQR over 1000 studies")
ax[0, 0].legend(frameon=False); plt.tight_layout(); os.makedirs("figures", exist_ok=True); fig.savefig("figures/two_panel_order_from_detectability.png", dpi=170)
