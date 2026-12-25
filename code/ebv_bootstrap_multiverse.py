
import sys, pickle, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.makedirs("results_raw", exist_ok=True)
import ebv_band_sim as S
S.N_MARKERS = 4
NS, NB = 300, 50
T = np.array([24, 18, 12, 8.0]); T0 = 24.0
SCN = {
 "A_cascade_a0.9": lambda x: 0.9*np.clip((T[None,:]-x[:,None])/T[None,:],0,1),
 "B_common_tuned": lambda x: np.array([0.9,0.421,0.291,0.17])[None,:]*np.clip((T0-x[:,None])/T0,0,1),
 "C_cascade_a0.6": lambda x: 0.6*np.clip((T[None,:]-x[:,None])/T[None,:],0,1),
 "D_common_untuned": lambda x: np.array([0.6,0.45,0.35,0.28])[None,:]*np.clip((T0-x[:,None])/T0,0,1),
}
def first_lead(flag, fit):
    for i, j in S.runs(flag & (fit > 0)):
        if (j - i) * S.STEP >= 2: return S.GRID[j]
    return np.nan
def analyze(x, Y, span, crit):
    L = S.loess_weights(x, span); nrm = np.sqrt((L**2).sum(1)); fit = L @ Y
    res = Y - np.stack([np.interp(x, S.GRID, fit[:, m]) for m in range(4)], 1)
    fl = np.abs(fit / (nrm[:, None] * res.std(0, ddof=1)[None, :])) > crit
    return [first_lead(fl[:, m], fit[:, m]) for m in range(4)]
def job(args):
    name, span = args
    eff = SCN[name]; out = []
    for s in np.random.SeedSequence(S.SEED + 3).spawn(NS):
        rng = np.random.default_rng(s)
        x = S.draw_leads(rng); Y = rng.standard_normal((len(x), 4)) + eff(x)
        L = S.loess_weights(x, span); nrm = np.sqrt((L**2).sum(1))
        E = rng.standard_normal((len(x), 400)); c = np.quantile(np.abs((L @ E)/nrm[:, None]).max(0), 0.95)
        orig = analyze(x, Y, span, c)
        bs = np.array([analyze(x[i], Y[i], span, c) for i in (rng.integers(0, len(x), len(x)) for _ in range(NB))])
        det = (~np.isnan(bs)).mean(0)
        iqr = np.array([np.subtract(*np.nanpercentile(bs[:, m], [75, 25])) if (~np.isnan(bs[:, m])).sum() > 5 else np.nan for m in range(4)])
        out.append((orig, det, iqr))
    pickle.dump(out, open(f"results_raw/boot_{name}_{span}.pkl", "wb"))
    return name, span
if __name__ == "__main__":
    from multiprocessing import Pool
    jobs = [(n, sp) for sp in (0.3, 0.5, 0.75) for n in SCN]
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs): print(r, flush=True)
