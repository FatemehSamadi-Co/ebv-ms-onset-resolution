
import numpy as np, pickle
from multiprocessing import Pool
d=np.load("results_raw/power_inputs.npz"); x=d["x"]; sl=d["sl"]; Sig=d["Sig"]; Tfit=d["Tfit"]; names=list(d["names"])
TG2=np.arange(3,32,1.0); NS=1000
def fit_pure2(Y,x):
    n=len(x);K=Y.shape[1];H=np.clip(TG2[None,:]-x[:,None],0,None);HH=(H**2).sum(0);HY=H.T@Y
    s=HY/HH[:,None];rss=(Y**2).sum(0)[None,:]-np.where(s>0,HY**2/HH[:,None],0);tb=rss.argmin(0)
    R1=np.stack([Y[:,m]-max(s[tb[m],m],0)*H[:,tb[m]] for m in range(K)],1);ld1=np.linalg.slogdet(R1.T@R1/n)[1]
    best=None
    for j in range(len(TG2)):
        R=Y-H[:,[j]]*np.maximum(s[j],0)[None,:];ld=np.linalg.slogdet(R.T@R/n)[1]
        if best is None or ld<best: best=ld
    return n*(best-ld1)-(K-1)*np.log(n)
def job(a):
    kind,pair,nn,gap,seed=a
    rng=np.random.default_rng(seed); hits=0
    if kind=="pair":
        ia,ib=names.index(pair[0]),names.index(pair[1]); sl2=np.array([sl[ia],sl[ib]]); Lc=np.linalg.cholesky(Sig[np.ix_([ia,ib],[ia,ib])]); TA=22.0
        for _ in range(NS):
            xx=rng.choice(x,nn,replace=True); Tv=np.array([TA,TA-gap]); mu=np.column_stack([sl2[m]*np.clip(Tv[m]-xx,0,None) for m in range(2)])
            hits+= fit_pure2(mu+rng.standard_normal((nn,2))@Lc.T,xx)>0
    else:
        Lc=np.linalg.cholesky(Sig); Tv=Tfit if kind=="cascade5" else np.full(5,28.0)
        for _ in range(NS):
            xx=rng.choice(x,nn,replace=True); mu=np.column_stack([sl[m]*np.clip(Tv[m]-xx,0,None) for m in range(5)])
            hits+= fit_pure2(mu+rng.standard_normal((nn,5))@Lc.T,xx)>0
    return (kind,"/".join(pair) if pair else "5markers",nn,gap,hits/NS)
if __name__=="__main__":
    jobs=[]
    for nn in (757,3000,6000):
        for gap in (0,3,6,9,12): jobs.append(("pair",("EBNA1_IgG","ANO2_IgG"),nn,gap,100+nn+gap))
    for nn in (757,6000):
        for gap in (0,6,12): jobs.append(("pair",("EAD_IgG","ZEBRA_IgG"),nn,gap,500+nn+gap))
    jobs.append(("cascade5",None,757,0,901)); jobs.append(("shared5",None,757,0,902))
    out=[]
    with Pool(2) as p:
        for r in p.imap_unordered(job,jobs): out.append(r); pickle.dump(out,open("results_raw/power1000.pkl","wb")); print(r,flush=True)
