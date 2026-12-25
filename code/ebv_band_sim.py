
import numpy as np
from scipy import stats, optimize

SEED = 20261224
N_SETS = 981
N_MARKERS = 6
GRID = np.linspace(1.0, 30.0, 59)
STEP = GRID[1] - GRID[0]
B_SUP = 400

def _lead_params():
    f = lambda p: [stats.gamma.ppf(.5, p[0], scale=p[1]) - 9, stats.gamma.ppf(.75, p[0], scale=p[1]) - stats.gamma.ppf(.25, p[0], scale=p[1]) - 10]
    return optimize.fsolve(f, [1.8, 5.5])
SHAPE, SCALE = _lead_params()

def draw_leads(rng, n=N_SETS):
    out = []
    while len(out) < n:
        x = rng.gamma(SHAPE, SCALE, size=n)
        out.extend(x[(x > 0.2) & (x < 35)].tolist())
    return np.array(out[:n])

def loess_weights(x, span, grid=GRID):
    n = len(x); k = int(np.ceil(span * n))
    d = x[None, :] - grid[:, None]
    D = np.abs(d)
    h = np.partition(D, k - 1, axis=1)[:, k - 1][:, None]
    u = np.clip(D / h, 0, 1)
    W = (1 - u ** 3) ** 3
    S0 = W.sum(1, keepdims=True); S1 = (W * d).sum(1, keepdims=True); S2 = (W * d * d).sum(1, keepdims=True)
    return W * (S2 - d * S1) / (S0 * S2 - S1 ** 2)

def runs(sig):
    out = []; i = 0; n = len(sig)
    while i < n:
        if sig[i]:
            j = i
            while j + 1 < n and sig[j + 1]: j += 1
            out.append((i, j)); i = j + 1
        else: i += 1
    return out

def one_study(rng, span, null=True, effect=None):
    x = draw_leads(rng)
    L = loess_weights(x, span)
    nrm = np.sqrt((L ** 2).sum(1))
    Y = rng.standard_normal((len(x), N_MARKERS))
    if effect is not None: Y = Y + effect(x)
    fit = L @ Y
    res = Y - np.stack([np.interp(x, GRID, fit[:, m]) for m in range(Y.shape[1])], 1)
    sig = res.std(0, ddof=1)
    E = rng.standard_normal((len(x), B_SUP))
    c = np.quantile(np.abs((L @ E) / nrm[:, None]).max(0), 0.95)
    se = nrm[:, None] * sig[None, :]
    t = fit / se
    return {'pointwise': np.abs(t) > 1.96, 'simultaneous': np.abs(t) > c, 'crit': c, 'fit': fit, 'se': se, 'x': x}

def summarize(flags_list):
    res = {}
    for meth in ['pointwise', 'simultaneous']:
        anyw = []; w2 = []; first = []
        for fl in flags_list:
            f = fl[meth]
            a = f.any(0); anyw.append(a)
            ww = []
            for m in range(f.shape[1]):
                rs = runs(f[:, m]); wid = [(j - i) * STEP for i, j in rs]
                ww.append(any(w >= 2 for w in wid))
                if rs: first.append(GRID[rs[-1][1]])
            w2.append(ww)
        anyw = np.array(anyw); w2 = np.array(w2)
        res[meth] = dict(marker_any=anyw.mean(), marker_2y=w2.mean(),
                         study_any_of6=anyw.any(1).mean(), study_ge2_markers=(anyw.sum(1) >= 2).mean(),
                         n_studies=len(flags_list), first_lead_median=float(np.median(first)) if first else np.nan)
    return res
