"""Hopping rate at leading order in Delta beside a near-extremal hole with a massless scalar, all orders in alpha.
Units E_b=1, E=s^2/2. Fixed energy: k_E ~ sinh(2 pi s)|Gamma(alpha+2is)|^2 ; semiclassical limit pi (2s)^(2alpha-1), T=s/(2 pi).
Canonical: weight s sinh(2 pi s) exp(-s^2/2T). Common prefactor Gamma(alpha)^2/Gamma(2 alpha) dropped from both."""
import mpmath as mp
mp.mp.dps=20
kE=lambda al,s: mp.sinh(2*mp.pi*s)*abs(mp.gamma(al+2j*s))**2
sc=lambda al,T: mp.pi*(4*mp.pi*T)**(2*al-1)
def can(fn,T):
    m=2*mp.pi*T; w=mp.sqrt(T); pts=[0,w,3*w]+[m+j*w for j in (4,8,14)]
    if m>3*w: pts=[0]+[max(0,m+j*w) for j in (-8,-4,0,4,8,14)]
    pts=sorted(set(pts)); W=lambda s:s*mp.exp(2*mp.pi*s-s*s/(2*T)-2*mp.pi**2*T)*(1-mp.exp(-4*mp.pi*s))/2
    return mp.quad(lambda s:W(s)*fn(s),pts)/mp.quad(W,pts)
if __name__=="__main__":
    print("rate/semiclassical and local power d ln k/d ln T (semiclassical power 2alpha-1)")
    for al in (0.5,0.75,1.0,1.5):
        print("alpha",al)
        for T in (1e-4,1e-3,1e-2,0.1,1,10,100):
            T=mp.mpf(T); a=can(lambda s:kE(al,s),T); b=can(lambda s:kE(al,s),T*1.05)
            print("  T/E_b=%-7s ratio %-10s power %s"%(mp.nstr(T,3),mp.nstr(a/sc(al,T),5),mp.nstr(mp.log(b/a)/mp.log(1.05),4)))
    print("averaged coherence at Delta=0, alpha=0.1, pole part <exp(-alpha s t)>: local decay power")
    for T in (0.01,):
        for t in (10,100,1e3,1e4,1e5):
            f=lambda t:can(lambda s:mp.exp(-0.1*s*t),mp.mpf(T)); 
            def g(t):
                w=mp.sqrt(T); W=lambda s:s*mp.sinh(2*mp.pi*s)*mp.exp(-s*s/(2*T)-0.1*s*t); c=min(w,10/mp.mpf(t)); return mp.quad(W,[0,c,4*c,12*c,40*c])
            print("  T/E_b",T,"E_b t",t,"power",mp.nstr(-mp.log(g(1.05*t)/g(t))/mp.log(1.05),4))
