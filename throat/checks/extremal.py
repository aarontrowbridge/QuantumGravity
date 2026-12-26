"""Extremal charged hole (r0=1, f=(1-1/r)^2, T=0): low-frequency power of the hole's spectral density
J ~ w^s, s=2h-1, from 'up' modes at fixed r=b. Scalar l=0,1; coupled light/gravity modes (Chandrasekhar/Moncrief)."""
import numpy as np
from scipy.integrate import solve_ivp
f=lambda r:(1-1/r)**2
rs=lambda r:r+2*np.log(r-1)-1/(r-1)
def V(kind):
    if kind[0]=='scalar': l=kind[1]; return lambda r:f(r)*(l*(l+1)/r**2+2*(1-1/r)/r**3)
    l,qj=kind[1:]; return lambda r:f(r)/r**2*(l*(l+1)-qj/r+4/r**2)
def up2(kind,w,b=3.0):
    v=V(kind); rhs=lambda r,y:[y[1]/f(r),(v(r)-w*w)*y[0]/f(r)]
    R=400/w; 
    # outgoing WKB start with first correction
    k=np.sqrt(w*w-v(R)+0j); h=1e-4*R; kp=(np.sqrt(w*w-v(R+h)+0j)-np.sqrt(w*w-v(R-h)+0j))/(2*h)*f(R)
    y0=[1+0j,1j*k-kp/(2*k)]
    kw=dict(method='DOP853',rtol=1e-10,atol=1e-40)
    s=solve_ivp(rhs,[R,b],y0,**kw); yb=s.y[:,-1]
    x=min(1e-3,w/2000); s=solve_ivp(rhs,[b,1+x],yb,**kw); p,dp=s.y[:,-1]
    k=np.sqrt(w*w-v(1+x)+0j); A=(p+dp/(1j*k))/2
    return abs(yb[0]/A)**2/w      # proportional to J(w) at fixed b
cases=[("scalar l=0",('scalar',0),1),("scalar l=1",('scalar',1),2),("light dipole l=1",('em',1,0.),3),
       ("light/gravity l=2, slow branch",('em',2,8.),2),("light/gravity l=2, fast branch",('em',2,-2.),4)]
for name,k,h in cases:
    w=[0.004,0.002,0.001]; J=[up2(k,x) for x in w]
    print("%-32s measured powers %.3f %.3f   expected 2h-1=%d"%(name,np.log(J[0]/J[1])/np.log(2),np.log(J[1]/J[2])/np.log(2),2*h-1),flush=True)
