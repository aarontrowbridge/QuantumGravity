"""Kondo/spin-boson coupling alpha of a charge q held in a superposition of two static
positions outside a Schwarzschild hole.  Units r_s=1, alpha in units q^2 alpha_fs.
Convention: off-diagonal element decays as exp(-2 pi alpha T t) = exp(-alpha kappa t).
Three routes: closed form; brute-force horizon integral; exterior thermal mode sum
(no horizon formula used).  Plus Gralla-Wei (2311.11461) eq. (151), alpha=C/2."""
import mpmath as mp, random
mp.mp.dps=30
pi=mp.pi
G=lambda e: e*mp.coth(e)-1 if e>mp.mpf('1e-12') else e*e/3
c_of=lambda b: 2*mp.mpf(b)-1            # c=(b-M)/M, r_s=1
def closed(b1,b2,cosg):
    c1,c2=c_of(b1),c_of(b2); w1,w2=1/mp.mpf(b1),1/mp.mpf(b2)
    e1,e2=mp.acoth(c1),mp.acoth(c2)
    e12=mp.acosh((c1*c2-cosg)/mp.sqrt((c1*c1-1)*(c2*c2-1)))
    return ((w1-w2)*(w1*G(e1)-w2*G(e2))+w1*w2*G(e12))/pi
def horizon(b1,b2,cosg):
    """(1/8pi^2) int |grad psi|^2, psi = w1 ln(c1-n.n1)-w2 ln(c2-n.n2)"""
    mp.mp.dps=15
    c1,c2=c_of(b1),c_of(b2); w1,w2=1/mp.mpf(b1),1/mp.mpf(b2); sg=mp.sqrt(1-cosg**2)
    def f(u,ph):
        s=mp.sqrt(1-u*u); n=(s*mp.cos(ph),s*mp.sin(ph),u)
        n1=(0,0,1); n2=(sg,0,cosg)
        d1=sum(a*b for a,b in zip(n,n1)); d2=sum(a*b for a,b in zip(n,n2))
        a1=-w1/(c1-d1); a2=w2/(c2-d2)
        v=[a1*x+a2*y for x,y in zip(n1,n2)]; vn=sum(a*b for a,b in zip(v,n))
        return sum(x*x for x in v)-vn*vn
    r=2*mp.quad(f,[-1,0,0.7,1],[0,pi/3,pi],maxdegree=6)/(8*pi**2)
    mp.mp.dps=30
    return r
def A_l(l,b):
    """static decaying A_t mode, =1 on the horizon: -2(z-1)Q_l'(z)"""
    z=c_of(b)
    Q=lambda n: mp.legenq(n,0,z,type=3).real
    dQ=l*(z*Q(l)-Q(l-1))/(z*z-1)
    return -2*(z-1)*dQ
def modesum(b1,b2,cosg,L=160):
    s=mp.mpf(0)
    for l in range(1,L+1):
        a1,a2=A_l(l,b1),A_l(l,b2)
        t=mp.mpf(2*l+1)/(l*(l+1))*(a1**2+a2**2-2*a1*a2*mp.legendre(l,cosg)); s+=t
        if l>12 and abs(a1)+abs(a2)<mp.mpf('1e-11'): break
    return s/(2*pi)
def GW(b):   # C/2 for unit proper dipole, r_s=1 => M=1/2, ; p^2=alpha_fs q^2 d^2
    M=mp.mpf(1)/2; r=mp.mpf(b)
    C=4*M**2/(3*pi*r**5)*(2*M*(3*r-5*M)/(r-2*M)+3*(r-2*M)*mp.log(1-2*M/r))
    return C/2
if __name__=="__main__":
    # A_l solves (r^2 A')' = l(l+1)A/f
    for l in (1,3):
        r=mp.mpf('1.7'); lhs=mp.diff(lambda x:x*x*mp.diff(lambda y:A_l(l,y),x),r); rhs=l*(l+1)*A_l(l,r)/(1-1/r)
        print("ODE residual l=%d: %s"%(l,mp.nstr(lhs/rhs-1,3)))
    random.seed(1)
    print("  b1     b2    cosg    closed        horizon-int   mode-sum")
    for b1,b2,cg in [(1.5,1.5,0.3),(1.3,2.2,-0.4),(3,3,-1),(1.2,1.9,0.8),(5,2,0.1)]:
        print("%5.2f %5.2f %6.2f  %s  %s  %s"%(b1,b2,cg,*[mp.nstr(x,10) for x in (closed(b1,b2,mp.mpf(cg)),horizon(b1,b2,mp.mpf(cg)),modesum(b1,b2,mp.mpf(cg)))]))
    print("small radial dipole vs Gralla-Wei (151):")
    for b in (1.05,1.5,3,20):
        e=mp.mpf('1e-8'); d=e/mp.sqrt(1-1/mp.mpf(b))
        print(b, mp.nstr(closed(b-e/2,b+e/2,mp.mpf(1))/d**2,10), mp.nstr(GW(b),10))
    print("far: radial*3pi b^6, transverse*12pi b^6 (->1):",
      mp.nstr(closed(2000-mp.mpf('1e-6')/2,2000+mp.mpf('1e-6')/2,mp.mpf(1))*1e12*3*pi*mp.mpf(2000)**6,8),
      mp.nstr(closed(2000,2000,mp.cos(mp.mpf('1e-6')))/(mp.mpf('2e-3'))**2*12*pi*mp.mpf(2000)**6,8))
    # near-horizon -> Rindler cusp: proper distance D, transverse L; cosh eta = 1+L^2/(2D^2)
    for D,L in [(1e-3,2e-3),(1e-3,2e-2)]:
        D=mp.mpf(D); L=mp.mpf(L); b=1+D*D/4
        print("Rindler limit",mp.nstr(closed(b,b,mp.cos(L)),8),mp.nstr(G(mp.acosh(1+L*L/(2*D*D)))/pi,8))
