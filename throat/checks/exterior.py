"""Massless scalar, l=0, extremal charged hole (r0=1): Ohmic noise at radius b from the hole ('up' modes) and from the sky ('in' modes).
Analytic, w->0: source strength at the mouth: potential on the horizon Q/(4 pi b); monopole seen from infinity Q sqrt(f(b)), sqrt f=1-1/b.
 charge that flips sign at fixed b: alpha_hole/alpha_sky=[1/(b-1)]^2 ; charge MOVED between b1 and b2: both proportional to (1/b1-1/b2)^2 -> ratio 1."""
import numpy as np
from scipy.integrate import solve_ivp
f=lambda r:(1-1/r)**2; V=lambda r:f(r)*2*(1-1/r)/r**3
def modes(w,bs):
    rhs=lambda r,y:[y[1]/f(r),(V(r)-w*w)*y[0]/f(r)]; kw=dict(method='DOP853',rtol=1e-11,atol=1e-40); R=600/w; x=min(1e-3,w/3000)
    # up: outgoing at infinity
    s=solve_ivp(rhs,[R,1+x],[1+0j,1j*w],dense_output=True,**kw); p,d=s.y[:,-1]; A=(p+d/(1j*w))/2; up=[s.sol(b)[0]/A for b in bs]
    # in: ingoing at horizon
    s=solve_ivp(rhs,[1+x,R],[1+0j,-1j*w],dense_output=True,**kw); p,d=s.y[:,-1]; B=(p-d/(1j*w))/2; inn=[s.sol(b)[0]/B for b in bs]
    return np.array(up),np.array(inn)
bs=np.array([1.5,3.,6.])
for w in (.003,.001):
    u,i=modes(w,bs); g=1-1/bs      # psi=r phi ; energy coupling Q sqrt(f) phi
    print("w=%.3f fixed b: hole/sky measured"%w,np.round(abs(u)**2/abs(i)**2,4)," expected",np.round(1/(bs-1)**2,4))
    a=g*u/bs; c=g*i/bs
    for j,k in ((0,1),(1,2)): print("    moved between b=%.1f and %.1f: hole/sky = %.4f (expected 1)"%(bs[j],bs[k],abs(a[j]-a[k])**2/abs(c[j]-c[k])**2))
    # absolute size against alpha=(Q^2/8pi^2)(1/b1-1/b2)^2 : spectral density rho/w=(1/4pi)*2pi*|dphi|^2/(4 pi w^2)... alpha=rho/(4pi w)*... ratio only
