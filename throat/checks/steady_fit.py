"""Can positive oscillators on a STEADY clock reproduce the one-pair function if their weights are fitted to it? -ln G(t)/G(t0) = sum_k 2 w_k (e^{-w t0}-e^{-w t}), w_k>=0 (NNLS)."""
import numpy as np
from scipy.optimize import nnls
from closure_test import exact
t=np.geomspace(.3,300,60)
for al in (.5,1.,1.5):
    g=-np.log([exact(al,float(x)) for x in t]); g-=g[0]; om=np.geomspace(1e-4,30,60); A=np.array([np.exp(-om*t[0])-np.exp(-om*x) for x in t]); w,r=nnls(A,g); fit=A@w
    dl=np.log(om[1]/om[0]); lo=(om>3e-2)&(om<.3)*1; print("alpha=%.1f: largest relative error of fitted steady-clock closure %.1e ; %d nonzero oscillators; total weight per log-frequency at w~0.02: %.2f (3/2 expected), at w~3: %.2f (2 alpha=%.1f)"%(al,abs(np.exp(-(fit-g))-1).max(),(w>0).sum(),w[(om>5e-3)&(om<.05)].sum()/np.log(10),w[(om>.9)&(om<9)].sum()/np.log(10),2*al))
