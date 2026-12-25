import numpy as np, ebv_band_sim as S
S.N_MARKERS = 4
T0 = 24.0
AMPS = np.array([0.9, 0.421, 0.291, 0.17])
def eff_cascade(x):
    T = np.array([24, 18, 12, 8.0])
    return 0.9 * np.clip((T[None, :] - x[:, None]) / T[None, :], 0, 1)
def eff_common(x):
    return AMPS[None, :] * np.clip((T0 - x[:, None]) / T0, 0, 1)
def first_lead(flag, fit):
    for i, j in S.runs(flag & (fit > 0)):
        if (j - i) * S.STEP >= 2: return S.GRID[j]
    return np.nan
def run_scn(eff, n=1000, span=0.5):
    out = []
    for s in np.random.SeedSequence(S.SEED + 1).spawn(n):
        r = S.one_study(np.random.default_rng(s), span, effect=eff)
        out.append([first_lead(r['simultaneous'][:, m], r['fit'][:, m]) for m in range(4)])
    return np.array(out)
