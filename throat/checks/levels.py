# Block between first passages of level u on both sides of t=0. Claims:
# X_u = int_block e^{phi-u} dt has Laplace transform 1/I_0(sqrt(8 C lam))^2 for large u, whatever the block length.
import numpy as np
from scipy.special import iv, gamma, kv
from scipy.linalg import eigh_tridiagonal
rng=np.random.default_rng(1)
def oneside(C,u,n):
    # walk from 0 to first passage of u; step grows with the depth below u, where e^{phi-u} is negligible
    p=np.zeros(n); R=np.zeros(n); T=np.zeros(n); act=np.ones(n,bool)
    for it in range(400000):
        i=np.where(act)[0]
        if len(i)==0: break
        d=u-p[i]; dt=C*np.maximum(.004,.02*np.maximum(d-12,0)**2); q=p[i]+np.sqrt(dt/C)*rng.standard_normal(len(i))
        cr=(q>=u)|(rng.random(len(i))<np.exp(-2*d*np.maximum(u-q,0)*C/dt))
        R[i]+=np.where(d<30,.5*dt*(np.exp(-d)+np.exp(np.minimum(q-u,0))),0); T[i]+=dt; p[i]=q; act[i[cr]]=False
    return R,T,~act
for C in (.25,1.):
    for u in (4.,8.):
        R,T,ok=oneside(C,u,4000); 
        print("C=%.2f u=%g median length %.0f, capped %.2f | mean R %.3f (2C=%.3f)"%(C,u,np.median(T),1-ok.mean(),R.mean(),2*C)," LT:"," ".join("%.3f/%.3f"%(np.exp(-l*R).mean(),1/iv(0,np.sqrt(8*C*l))) for l in (.5/C,2/C,8/C)))
# Reduction: clock eliminated, H = D^2/2C + H_B. One flipped block lives in the representation H_B=e^x, D=-i d/dx, V|0> = e^{alpha x}/sqrt(Gamma(2alpha))
def G_exact(a,C,t):
    s=np.linspace(1e-4,60,400001); from scipy.special import loggamma
    lg=4*loggamma(a+1j*s).real-loggamma(2*a).real+2*np.pi*s+np.log(s*(1-np.exp(-4*np.pi*s))/2)
    f=np.exp(lg-t*s*s/(2*C)); return np.trapezoid(f,s)
def G_red(a,C,t,x=np.linspace(-60,9,6001)):
    h=x[1]-x[0]; d=1/(C*h*h)+np.exp(x); e=-.5/(C*h*h)*np.ones(len(x)-1); v=np.exp(a*x)/np.sqrt(gamma(2*a))
    # apply exp(-tH) by Crank-Nicolson-free route: rational (Pade) via eigen-decomposition
    w,U=eigh_tridiagonal(d,e,select='v',select_range=(-1,60/t+5)); c=U.T@v*h; return (np.exp(-t*w)*c*c).sum()/h
for a in (.5,1.5):
    C=.5; r=[G_red(a,C,t)/G_exact(a,C,t) for t in (.5,2,8,32)]; print("alpha",a,"reduced / exact (constant ratio expected):",np.round(np.array(r)/r[1],5), "ratio*(pi^2)*..",r[1]*(8*C)**(2*a))
