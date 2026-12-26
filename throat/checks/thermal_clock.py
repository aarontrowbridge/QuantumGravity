"""Claim: a hole at energy E = s^2/2C is the zero-temperature problem with the clock variable phi given momentum s.
Two-flip function at fixed E:  G_E(tau) = exp(s^2 tau/2C) < cos(s(phi2-phi1)) [f1'f2'/(f1-f2)^2]^alpha >_free walk   (C=1).
Compare with the exact Schwarzian expression, and with the n-oscillator closure on the same walks."""
import numpy as np, mpmath as mp
from closure_test import walks
from closure_test2 import closure
def exact(al,s,t):
    n=(2.0)**(-2*al)/mp.pi**2/mp.gamma(2*al); g=lambda x:abs(mp.gamma(al+1j*x))**2
    w=1/mp.sqrt(t); top=2*al+s+12*w+3
    return float(n*mp.quad(lambda x:x*mp.sinh(2*mp.pi*x)*g(s+x)*g(s-x)*mp.exp(-(x*x-s*s)*t/2),mp.linspace(0,top,40)))
if __name__=="__main__":
    print("alpha s  2piT/E_b  tau  exact      walk/exact   error   closure n=8, 12 / exact")
    for al in (0.5,1.0,1.5):
        for s,t in ((0.5,1),(0.5,4),(0.5,16),(1,1),(1,4),(2,1),(2,2)):
            a=[];b=[];c=[]
            for _ in range(24):
                p,F=walks(10000,t,16); ph=np.cos(s*p)*np.exp(s*s*t/2); a.append((ph*(np.exp(p)/F**2)**al).mean()); b.append((ph*closure(p,F,al,8,4.,16.)).mean()); c.append((ph*closure(p,F,al,12,4.,16.)).mean())
            e=exact(al,s,t); print("%.1f  %.1f  %.2f  %2d  %.4e   %.4f  %.4f   %.4f %.4f"%(al,s,s,t,e,np.mean(a)/e,np.std(a)/e/np.sqrt(23),np.mean(b)/e,np.mean(c)/e),flush=True)
