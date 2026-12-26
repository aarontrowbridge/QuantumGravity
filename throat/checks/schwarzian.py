"""Tunnelling operator next to a near-extremal hole with a massless scalar: exact two-point function.
Flipping a constant source of a massless AdS2 scalar gives exactly [f1'f2'/(f1-f2)^2]^alpha, i.e. a
Schwarzian bilocal of dimension alpha.  Units E_b=1 (=1/C), E=s^2/2, rho ~ s sinh(2 pi s) ds."""
import mpmath as mp
mp.mp.dps=25
def w(al,s,sp):  # spectral weight in s'
    g=lambda x:mp.gamma(al+1j*x)
    return sp*mp.sinh(2*mp.pi*sp)*abs(g(s+sp))**2*abs(g(s-sp))**2/mp.gamma(2*al)
def GE(al,tau): # Euclidean, from E=0
    c=mp.sqrt(1/mp.mpf(tau)); return mp.quad(lambda x:w(al,0,x)*mp.exp(-tau*x*x/2),[0,al/2,al,2*al+c,4*c+2*al,10*c+3,20*c+6])
def GR(al,s,t,eps=0.05):
    # small Gaussian damping = shift t -> t-i eps, does not change the decay rate
    return mp.quad(lambda x:w(al,s,x)*mp.exp(-1j*t*(x*x-s*s)/2-eps*(x*x-s*s)/2),mp.linspace(0,s+50,int(100+30*t)))
if __name__=="__main__":
    print("zero temperature: local power of G(tau); semiclassical would be 2 alpha at all times, Schwarzian -> 3/2")
    print("alpha   tau=1e-3   1e-1    10    1e3    1e5   1e7")
    for al in (0.1,0.3,0.7,1.0,1.5):
        print("%.1f  "%al,"  ".join(mp.nstr(-mp.log(GE(al,1.1*t)/GE(al,t))/mp.log(1.1),4) for t in (1e-3,1e-1,10,1e3,1e5,1e7)))
    print("ground-state noise enhancement: weight ratio (h=1) vs coth(pi sqrt(2w)):")
    for om in (0.01,0.1,1.,5.):
        s=mp.sqrt(2*mp.mpf(om)); r=w(1,0,s)/s/ (4*mp.pi**2*om)   # rho|O|^2/(semiclassical ~ omega)
        print(om, mp.nstr(r/mp.coth(mp.pi*s),12))
    print("finite energy: decay rate of |G_E(t)| vs 2 pi alpha T = alpha s, s=sqrt(2E/E_b)")
    for al,s in ((0.1,4),(0.3,4),(0.6,6),(1.2,4)):
        a=[abs(GR(al,s,t)) for t in (2,2.5)]
        print(al,s,"rate",mp.nstr(mp.log(a[0]/a[1])/0.5,6),"predicted",al*s)
