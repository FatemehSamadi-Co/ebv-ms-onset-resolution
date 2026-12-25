"""Reconstruct person-level points from the VECTOR scatter plots of Figure S2 in the open-access supplement of
Grut et al., Brain 2026 (DOI 10.1093/brain/awag283), then run the analyses used in the post.
Usage: python reconstruct_and_analyze.py --pdf Supplementary-material-for-lyctic-Epstein-Bar.pdf --out results_raw
Requires: pdfplumber, numpy, pandas. The reconstructed per-person CSVs are written to --out and should NOT be redistributed
before the original authors have commented (values are approximate: axis clipping, merged sets, assumed Loess settings)."""
import argparse, os, sys, numpy as np, pandas as pd, pdfplumber
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ebv_band_sim as S

ROWS_TOP = [43.9, 156.3, 268.8, 381.3, 493.7, 606.2, 718.6]; H = 85.8
MARKERS = ["VCA_IgG", "VCA_IgM", "EAD_IgG", "ZEBRA_IgG", "EBNA1_IgG", "ANO2_IgG", "sNfL"]
FIVE = ["VCA_IgM", "EAD_IgG", "ZEBRA_IgG", "EBNA1_IgG", "ANO2_IgG"]
M6 = ["VCA_IgG", "VCA_IgM", "EAD_IgG", "ZEBRA_IgG", "EBNA1_IgG", "ANO2_IgG"]

def nearest_ticks(pos, labels, tol=1.6):
    out = []
    for v, c in labels:
        cand = [q for q in pos if abs(q - c) < tol]
        if not cand: return None
        out.append((float(v), min(cand, key=lambda q: abs(q - c))))
    return out

def extract(pdf_path):
    p = pdfplumber.open(pdf_path).pages[2]
    words = p.extract_words()
    hl = [l for l in p.lines if abs(l["top"] - l["bottom"]) < 0.01 and (l["x1"] - l["x0"]) < 3.5]
    vl = [l for l in p.lines if abs(l["x0"] - l["x1"]) < 0.01 and (l["bottom"] - l["top"]) < 3.5]
    pts = [((c["x0"] + c["x1"]) / 2, (c["top"] + c["bottom"]) / 2) for c in p.curves if abs(c["width"] - 0.6) < 0.05]
    P = {}
    for x, y in pts:
        for i, t in enumerate(ROWS_TOP):
            if t - 1 <= y <= t + H + 1:
                col = 0 if x < 305 else 1
                if (col == 0 and 53 <= x <= 275) or (col == 1 and 332 <= x <= 556): P.setdefault((i, col), []).append((x, y))
    pan = {}
    for (row, col), lst in P.items():
        t = ROWS_TOP[row]
        xs = [(w["text"], (w["x0"] + w["x1"]) / 2) for w in words if t + H - 1 < w["top"] < t + H + 14 and ((53 < w["x0"] and w["x1"] < 276) if col == 0 else (330 < w["x0"] and w["x1"] < 557)) and w["text"].lstrip("-").isdigit()]
        ys = [(w["text"], (w["top"] + w["bottom"]) / 2) for w in words if t - 3 < (w["top"] + w["bottom"]) / 2 < t + H + 3 and ((25 < w["x0"] and w["x1"] < 54.5) if col == 0 else (300 < w["x0"] and w["x1"] < 334.5)) and w["text"].lstrip("-").replace(".", "").isdigit()]
        xr = (53, 60) if col == 0 else (300, 340); xr2 = (53, 280) if col == 0 else (330, 560)
        ypos = [l["top"] for l in hl if xr[0] < l["x1"] < xr[1] and t - 1 < l["top"] < t + H + 1]
        xpos = [l["x0"] for l in vl if xr2[0] < l["x0"] < xr2[1] and abs(l["top"] - (t + H)) < 0.6]
        ty = nearest_ticks(ypos, ys); tx = nearest_ticks(xpos, xs)
        ay = np.polyfit([q for v, q in ty], [v for v, q in ty], 1); ax = np.polyfit([q for v, q in tx], [v for v, q in tx], 1)
        arr = np.array(lst); pan[(row, col)] = dict(t=np.polyval(ax, arr[:, 0]), v=np.polyval(ay, arr[:, 1]))
    return pan

def align(pan, col):
    ref = pan[(0, col)]["t"]; n = len(ref); df = pd.DataFrame({"t": ref})
    for row, nm in enumerate(MARKERS):
        tp, vp = pan[(row, col)]["t"], pan[(row, col)]["v"]; vals = np.full(n, np.nan); j = 0
        for a, b in zip(tp, vp):
            while j < n and abs(ref[j] - a) > 0.01: j += 1
            if j >= n: break
            vals[j] = b; j += 1
        df[nm] = vals
    return df

def pair_sets(dc, dk):
    ct = np.sort(dc["t"].values)
    def sc(s):
        kt = dk["t"].values + s; idx = np.clip(np.searchsorted(ct, kt), 1, len(ct) - 1)
        return (np.minimum(np.abs(kt - ct[idx - 1]), np.abs(kt - ct[idx])) < 0.0007).mean()
    shift = max(np.linspace(-0.05, 0.05, 2001), key=sc)
    cases_t = dc["t"].values; order = np.argsort(cases_t); cl = np.zeros(len(cases_t), int); cid = 0
    for i in range(1, len(order)):
        if cases_t[order[i]] - cases_t[order[i - 1]] > 0.002: cid += 1
        cl[order[i]] = cid
    dc["cl"] = cl
    cs = cases_t[order]; kt = dk["t"].values + shift; idx = np.clip(np.searchsorted(cs, kt), 1, len(cs) - 1)
    nn = np.where(np.abs(kt - cs[idx - 1]) < np.abs(kt - cs[idx]), order[idx - 1], order[idx]); dk["cl"] = cl[nn]
    return dc, dk, shift

def set_ratio(dc, dk, m, lod=50.0):
    c = dc[["t", "cl", m]].dropna(); k = dk[["cl", m]].dropna().copy(); k["lv"] = np.log2(np.maximum(k[m], lod))
    g = k.groupby("cl")["lv"].mean(); c = c.assign(lc=np.log2(np.maximum(c[m], lod))); c["lk"] = c["cl"].map(g); c = c.dropna(subset=["lk"])
    return -c["t"].values, (c["lc"] - c["lk"]).values

GRID2 = np.linspace(0.5, 33, 66)
def loess_w(x, grid, span=0.75, deg=2):
    n = len(x); k = int(np.ceil(span * n)); L = np.zeros((len(grid), n))
    for gi, g in enumerate(grid):
        d = x - g; D = np.abs(d); h = np.partition(D, k - 1)[k - 1]; u = np.clip(D / h, 0, 1); w = (1 - u ** 3) ** 3
        X = np.vander(d, deg + 1, increasing=True); XtW = X.T * w; L[gi] = np.linalg.solve(XtW @ X, XtW)[0]
    return L

def windows(fit, se, c):
    sig = np.abs(fit) > c * se
    return [(round(GRID2[j], 1), round(GRID2[i], 1), "cases>" if fit[i] > 0 else "ctrl>") for i, j in S.runs(sig)]

TG2 = np.arange(3, 32, 1.0)
def fit_pure(Y, x):
    n = len(x); K = Y.shape[1]; Hh = np.clip(TG2[None, :] - x[:, None], 0, None); HH = (Hh ** 2).sum(0); HY = Hh.T @ Y
    s = HY / HH[:, None]; rss = (Y ** 2).sum(0)[None, :] - np.where(s > 0, HY ** 2 / HH[:, None], 0); tb = rss.argmin(0)
    R1 = np.stack([Y[:, m] - max(s[tb[m], m], 0) * Hh[:, tb[m]] for m in range(K)], 1); ld1 = np.linalg.slogdet(R1.T @ R1 / n)[1]
    best = None
    for j in range(len(TG2)):
        R = Y - Hh[:, [j]] * np.maximum(s[j], 0)[None, :]; ld = np.linalg.slogdet(R.T @ R / n)[1]
        if best is None or ld < best[0]: best = (ld, TG2[j])
    ldn = np.linalg.slogdet(Y.T @ Y / n)[1]
    return TG2[tb], best[1], n * (best[0] - ld1) - (K - 1) * np.log(n), n * (ldn - ld1) - K * np.log(n), s, tb, R1

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pdf", required=True); ap.add_argument("--out", default="results_raw"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pan = extract(a.pdf); dc = align(pan, 0); dk = align(pan, 1); dc, dk, shift = pair_sets(dc, dk)
    print("cases", len(dc), "controls", len(dk), "calibration shift", round(shift, 4))
    dc.to_csv(f"{a.out}/reconstructed_cases_from_FigureS2.csv", index=False); dk.to_csv(f"{a.out}/reconstructed_controls_from_FigureS2.csv", index=False)
    rows = []
    for m in MARKERS:
        x, y = set_ratio(dc, dk, m); k = (x > 0) & (x < 36); x, y = x[k], y[k]
        L = loess_w(x, GRID2); fit = L @ y; res = y - np.interp(x, GRID2, fit); se = res.std(ddof=1) * np.sqrt((L ** 2).sum(1))
        rng = np.random.default_rng(1); E = rng.standard_normal((len(x), 500)); c = np.quantile(np.abs((L @ E) / np.sqrt((L ** 2).sum(1))[:, None]).max(0), 0.95)
        rows.append(dict(marker=m, n_sets=len(x), crit=round(c, 2), pointwise=str(windows(fit, se, 1.96)), simultaneous=str(windows(fit, se, c))))
    pd.DataFrame(rows).to_csv(f"{a.out}/loess_windows_local_quadratic_span0.75.csv", index=False)
    tab = pd.DataFrame({"x": -dc["t"]})
    for m in M6:
        k = dk[["cl", m]].dropna().copy(); k["lv"] = np.log2(np.maximum(k[m], 50)); g = k.groupby("cl")["lv"].mean()
        tab[m] = np.log2(np.maximum(dc[m], 50)) - dc["cl"].map(g)
    T6 = tab.dropna(); T6 = T6[(T6.x > 0.5) & (T6.x < 35)].reset_index(drop=True); x = T6["x"].values
    pd.DataFrame(np.log2(np.maximum(dc[MARKERS], 50))).corr(method="spearman").round(3).to_csv(f"{a.out}/corr_cases_log2MFI_spearman.csv")
    T6[M6].corr(method="spearman").round(3).to_csv(f"{a.out}/corr_withinset_ratio_spearman.csv")
    Y5 = T6[FIVE].values; T1, T0, dB, dN, s, tb, R1 = fit_pure(Y5, x); n = len(x)
    sl = np.array([max(s[tb[m], m], 0) for m in range(5)]); Sig = R1.T @ R1 / n
    rng = np.random.default_rng(7); bs = [fit_pure(Y5[i], x[i]) for i in (rng.integers(0, n, n) for _ in range(400))]
    Tb = np.array([b[0] for b in bs]); dBb = np.array([b[2] for b in bs])
    out = pd.DataFrame(dict(marker=FIVE, onset_T_hat=T1, boot_CI_low=np.percentile(Tb, 2.5, 0), boot_CI_high=np.percentile(Tb, 97.5, 0), slope=sl.round(4), resid_sd=np.sqrt(np.diag(Sig)).round(2)))
    out["shared_T"] = T0; out["dBIC_separate_vs_shared"] = round(dB, 1); out["frac_boot_separate_favoured"] = (dBb > 0).mean()
    out.to_csv(f"{a.out}/joint_hinge_onset_model.csv", index=False); print(out.to_string())
    np.savez(f"{a.out}/power_inputs.npz", x=x, sl=sl, Sig=Sig, Tfit=T1, names=np.array(FIVE))
if __name__ == "__main__": main()
