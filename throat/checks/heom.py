"""Tunnelling two-level system in a bath with T=kappa/2pi (kappa=1), Ohmic below a cutoff wc ~ kappa.
H=-(D/2)sx+(sz/2)xi, J_xi=2 pi alpha w wc^2/(w^2+wc^2). Exact numerics (HEOM, Matsubara+Tanimura terminator).
Reports the slowest population mode (real => incoherent) and the crossover D_c; compares with
D_c=alpha/2 (weak coupling), golden rule with the exact kernel, and k=D^2/alpha."""
import numpy as np, itertools, sys
import scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.integrate import quad
wc=1.4; be=2*np.pi
def coeff(al,K):
    lam=np.pi*al*wc
    xi,et=pade(K) if K<50 else (2*np.pi*np.arange(1,K+1),np.ones(K))
    # n(x)+1/2 = 1/x + sum 2 eta x/(x^2+xi^2); coth(x/2)=2(n+1/2)
    c0=1/(be*wc/2)-sum(4*e*be*wc/(x*x-(be*wc)**2) for x,e in zip(xi,et))
    c=[lam*wc*(c0-1j)]; nu=[wc]
    for x,e in zip(xi,et):
        v=x/be; c.append(4*lam*wc*v*e/(be*(v*v-wc*wc))); nu.append(v)
    return np.array(c,complex),np.array(nu),lam
def pade(N):
    """[N-1/N] Pade poles/residues of the Bose function (Hu, Xu, Yan 2010)"""
    b=lambda m:2*m+1
    M=2*N; A=np.zeros((M,M)); 
    for m in range(1,M): A[m-1,m]=A[m,m-1]=1/np.sqrt(b(m)*b(m+1))
    xi=np.sort(2/np.linalg.eigvalsh(A)[N:])[:N]
    M=2*N-1; A=np.zeros((M,M))
    for m in range(1,M): A[m-1,m]=A[m,m-1]=1/np.sqrt(b(m+1)*b(m+2))
    ze=np.sort(2/np.linalg.eigvalsh(A)[N:])[:N-1]
    et=[]
    for j in range(N):
        r=0.5*N*b(N+1)
        for k in range(N-1): r*=(ze[k]**2-xi[j]**2)
        for k in range(N):
            if k!=j: r/=(xi[k]**2-xi[j]**2)
        et.append(r)
    return xi,np.array(et)
sx=np.array([[0,1],[1,0]],complex); sz=np.diag([1,-1]).astype(complex); I=np.eye(2)
Lm=lambda A:np.kron(A,I); Rm=lambda A:np.kron(I,A.T)
def build(al,D,K,N):
    c,nu,lam=coeff(al,K); Q=sz/2; H=-D/2*sx
    idx=[n for n in itertools.product(range(N+1),repeat=K+1) if sum(n)<=N]; pos={n:i for i,n in enumerate(idx)}
    # terminator: residual delta-correlated part
    tot=2*lam/(be*wc)-0; 
    resid=2*lam/(be*wc)-sum((c[k]/nu[k]).real for k in range(K+1))
    Qc=Lm(Q)-Rm(Q); L0=-1j*(Lm(H)-Rm(H))-resid*Qc@Qc
    M=len(idx); rows=[]
    A=sp.kron(sp.eye(M),sp.csr_matrix(L0))+sp.kron(sp.diags([-sum(a*b for a,b in zip(n,nu)) for n in idx]),sp.eye(4)); 
    for k in range(K+1):
        s=np.sqrt(abs(c[k])); r1=[];c1=[];v1=[];r2=[];c2=[];v2=[]
        for n,i in pos.items():
            up=n[:k]+(n[k]+1,)+n[k+1:]
            if up in pos: r1.append(i);c1.append(pos[up]);v1.append(np.sqrt(n[k]+1)*s)
            if n[k]>0:
                dn=n[:k]+(n[k]-1,)+n[k+1:]; r2.append(i);c2.append(pos[dn]);v2.append(np.sqrt(n[k])/s)
        A=A+sp.kron(sp.csr_matrix((v1,(r1,c1)),(M,M)),sp.csr_matrix(-1j*Qc))
        A=A+sp.kron(sp.csr_matrix((v2,(r2,c2)),(M,M)),sp.csr_matrix(-1j*(c[k]*Lm(Q)-np.conj(c[k])*Rm(Q))))
    return A.tocsc(),M
def modes(al,D,K,N):
    """eigenvalues visible in <sz>(t) from the state |up>: Prony-free, use projected Krylov of odd sector"""
    A,M=build(al,D,K,N)
    ev,V=sl.eigs(A,k=6,sigma=1e-4+0j)
    if D>0.3:   # oscillating pair may sit far from zero
        e2,V2=sl.eigs(A,k=6,sigma=0.7j*D-0.1); ev=np.r_[ev,e2]; V=np.c_[V,V2]
    out=[]
    for e,v in zip(ev,V.T):
        z=v[0]-v[3]; n=np.linalg.norm(v[:4])
        if abs(e)>1e-8 and abs(z)>1e-6*n: out.append(e)
    return sorted(out,key=lambda e:abs(e.real))
def golden(al,D,K=400):
    c,nu,lam=coeff(al,K)
    def g(t):
        r=np.sum(c*(nu*t-1+np.exp(-nu*t))/nu**2); return r+1j*lam*t
    f=lambda t:np.exp(-g(t)).real
    return D*D*sum(quad(f,a,b,limit=200)[0] for a,b in [(0,1),(1,10),(10,60),(60,60+60/al)])
if __name__=="__main__":
    xi,et=pade(4); x=3.0; print("Pade check coth:",2/x+sum(4*e*x/(x*x+y*y) for y,e in zip(xi,et)),1/np.tanh(x/2))
    A,M=build(0.3,0.0,2,8); ev=sl.eigs(A,k=4,sigma=1e-4+0j)[0]
    print("pure dephasing check: rate should be alpha=0.3:",np.round(sorted(-ev.real),6),flush=True)
    print("alpha   D    rate/D^2 (K=2)  (K=3)   golden rule   1/alpha",flush=True)
    for al,N,N3 in [(0.05,6,6),(0.1,7,7),(0.25,9,8),(0.5,11,10),(1.0,15,12),(1.5,19,16)]:
        D=min(0.02,0.1*al)
        r=[-modes(al,D,K,n)[0].real/D**2 for K,n in ((2,N),(3,N3))]
        print("%.2f  %.3f  %.5f  %.5f  %.5f  %.5f"%(al,D,*r,golden(al,1.0),1/al),flush=True)
    print("alpha  crossover D_c   alpha/2   ratio",flush=True)
    for al,N in [(0.02,5),(0.05,6),(0.1,7),(0.25,9),(0.5,12),(1.0,15)]:
        coh=lambda D: abs(modes(al,D,2,N)[0].imag)>1e-6
        D=0.4*al
        while not coh(D) and D<4: D*=1.1
        if D>=4: print("%.2f none below 4"%al); continue
        lo,hi=D/1.1,D
        for _ in range(9):
            mid=(lo+hi)/2; lo,hi=(lo,mid) if coh(mid) else (mid,hi)
        print("%.2f  %.4f  %.4f  %.3f"%(al,hi,al/2,2*hi/al),flush=True)
