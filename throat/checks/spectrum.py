"""Full spectral density J(w) seen by a small radial dipole outside Schwarzschild (r_s=1, kappa=1/2, T=1/4pi).
rho(w)=2pi sum_l l(l+1)(2l+1)/(4pi b^4) (|psi_up|^2+|psi_in|^2), psi normalised to 1/sqrt(4 pi w).
Ohmic coefficient from w->0 must equal the closed form. Flat space must give w^3/(3pi)."""
import numpy as np, sys
from scipy.integrate import solve_ivp
from scipy.special import spherical_jn
sys.path.insert(0,'.')
import mpmath as mp
from alpha_exact import GW
def modes(l,w,b):
    f=lambda r:1-1/r; L=l*(l+1)
    # psi as function of r: f (f psi')' + (w^2 - f L/r^2) psi=0 ; y=(psi, f psi')
    rhs=lambda r,y:[y[1]/f(r),-(w*w-f(r)*L/r**2)*y[0]/f(r)]
    rs=lambda r:r+np.log(r-1)
    kw=dict(method='DOP853',rtol=1e-10,atol=1e-30)
    # up: outgoing at infinity, asymptotic series in 1/r
    R=max(60*(l+1)/w,200.0); 
    # series psi=e^{iw r*} sum a_n r^-n ; recursion: 2iw(n+1)a_{n+1} = [n(n+1)-L] a_n - (n^2-1) a_{n-1}
    a=[1.0+0j]; 
    for n in range(0,14):
        am=a[n-1] if n>=1 else 0
        a.append(((n*(n+1)-L)*a[n]-(n*n-1)*am)/(2j*w*(n+1))*1.0)
    # sign fixed by checking the residual numerically below
    def ser(sig):
        aa=[1.0+0j]
        for n in range(0,10):
            am=aa[n-1] if n>=1 else 0
            aa.append(sig*((n*(n+1)-L)*aa[n]-(n*n-1)*am)/(2j*w*(n+1)))
        r=R; p=sum(x*r**(-k) for k,x in enumerate(aa)); dp=sum(-k*x*r**(-k-1) for k,x in enumerate(aa)); d2=sum(k*(k+1)*x*r**(-k-2) for k,x in enumerate(aa))
        F=f(r); res=F*F*d2+F*(1/r**2)*dp+2j*w*F*dp-F*L/r**2*p
        return abs(res),p,F*dp+1j*w*p
    c=min((ser(+1),ser(-1)),key=lambda t:t[0]); ph=np.exp(1j*w*rs(R)); y0=[c[1]*ph,c[2]*ph]
    x0=1+1e-7*min(1,1/(L+w*w))
    s=solve_ivp(rhs,[R,b],np.array(y0,complex),**kw); yb=s.y[:,-1]
    s=solve_ivp(rhs,[b,x0],yb,**kw); p,dp=s.y[:,-1]; e=np.exp(1j*w*rs(x0))
    A=(p+dp/(1j*w))/2/e
    up=yb[0]/A
    e=np.exp(-1j*w*rs(x0)); s=solve_ivp(rhs,[x0,b],np.array([e,-1j*w*e]),**kw); yb=s.y[:,-1]
    s=solve_ivp(rhs,[b,R],yb,**kw); p,dp=s.y[:,-1]
    # match to series in/out at R
    o=(c[1]*ph,c[2]*ph); i=(np.conj(o[0]),np.conj(o[1]))
    M=np.array([[o[0],i[0]],[o[1],i[1]]]); Bo,Bi=np.linalg.solve(M,[p,dp]); inn=yb[0]/Bi
    # Wronskian check |A| relation: transmission equal
    return abs(up)**2,abs(inn)**2,abs(1/A)**2,abs(1/Bi)**2
def rho(w,b,Lmax=60):
    U=I=0;err=0
    for l in range(1,Lmax):
        u,i,t1,t2=modes(l,w,b); k=l*(l+1)*(2*l+1)/(4*np.pi*b**4)*2*np.pi/(4*np.pi*w)
        U+=k*u; I+=k*i; err=max(err,abs(t1/t2-1))
        if k*(u+i)<1e-7*(U+I): break
    return U,I,l,err
if __name__=="__main__":
    k=0.5; T=1/(4*np.pi)
    print("columns: w/kappa  J/w normalised to its w->0 closed-form value: hole part, sky part, total; lmax; transmission mismatch (at w>=3 kappa, b=1.02 the mismatch comes from the highest, negligible l of the sky part)")
    for b in [float(x) for x in sys.argv[1:]]:
        # S(0)=T rho/w; Gamma=(q dr)^2 e^2 S/4=pi alpha T, e^2=4 pi alpha_fs  ->  alpha/(q^2 afs dr^2)=rho/w
        a0=float(GW(b))/(1-1/b)
        print("b=%g r_s, closed-form alpha/(q^2 afs dr^2)=%.6g"%(b,a0),flush=True)
        for x in [0.02,0.1,0.3,0.5,1,1.5,2,3,5]:
            U,I,l,er=rho(x*k,b); w=x*k
            print("  %5.2f  %.5f  %.5f  %.5f   flat-vacuum/alpha0=%.4f  %d %.0e"%(x,U/w/a0,I/w/a0,(U+I)/w/a0,w*w/(3*np.pi)/a0,l,er),flush=True)
