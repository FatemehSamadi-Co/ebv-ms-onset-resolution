
import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ebv_bootstrap_multiverse as mv
def mk(a,T): return lambda x: np.array(a)[None,:]*np.clip((np.array(T)[None,:]-x[:,None])/np.array(T)[None,:],0,1)
mv.SCN["E1_cascade_hetero_T24-8"]=mk([0.9,0.586,0.45,0.355],[24,20,16,12])
mv.SCN["E2_cascade_hetero_T24-18"]=mk([0.9,0.48,0.336,0.218],[24,22,20,18])
if __name__=="__main__":
    from multiprocessing import Pool
    with Pool(2) as p:
        for r in p.imap_unordered(mv.job,[("E1_cascade_hetero_T24-8",0.5),("E2_cascade_hetero_T24-18",0.5)]): print(r,flush=True)
