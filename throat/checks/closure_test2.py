"""Repaired closure, version 2. Each flip carries min(1, w_min e^phi)^alpha (smoothed): modes faster than the physical cutoff do not dress the flip.
Same walks for the exact weight and the closure. Grid from w_max=wM downwards, ratio r."""
import numpy as np
from closure_test import exact,noise,expo,calib,walks
def grid(n,r,wM): return wM*r**(-np.arange(n)[::-1].astype(float))
r=4.0; c,_=calib(r)
# sum_k ln r e^{-w_k F} = n ln r - sum(1-e^-) = n ln r - (ln(w_max F)+c)  =>  = -ln(F w_min_eff), w_min_eff = w_max e^c / r^n
def eff(n,r,wM): return wM*np.exp(c)/r**n
def closure(p,F,al,n,r,wM):
    w=grid(n,r,wM); m=eff(n,r,wM); d=lambda ph:(1/(1+1/(m*np.exp(ph))))**al
    return d(0*p)*d(p)*np.exp(2*al*sum(np.log(r)*np.exp(-x*F) for x in w))
if __name__=="__main__":
    ns=(4,6,8,10,12,16); print("closure/exact for n =",ns," | statistical error | old/exact | noise-matched/exact")
    for al in (0.5,1.0,1.5):
        for t in (1,4,16,64):
            A=[];E=[]
            for _ in range(20):
                p,F=walks(10000 if t<64 else 6000,t,16 if t<64 else 8); E.append(((np.exp(p)/F**2)**al).mean()); A.append([closure(p,F,al,n,r,16.0).mean() for n in ns])
            A=np.array(A);E=np.array(E);ex=exact(al,t)
            print("alpha %.1f t %3d exact %.3e | "%(al,t,ex)+" ".join("%.3f"%x for x in A.mean(0)/E.mean())+" | %.3f | %.3f | %.3f"%(E.std()/E.mean()/np.sqrt(20),t**(-2*al)/ex,noise(al,t)/ex),flush=True)
