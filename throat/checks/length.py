import numpy as np, itertools
from scipy.special import kv
from scipy.linalg import expm
rng=np.random.default_rng(3)
# (1) Exactly solvable limit ("stack model"): nearest-neighbour clock; every descent of one level with its matching return may carry a flip pair, weight g.
# Claim: with back-reaction included, clock stays a free walk on closed paths and <s(a)s(b)> = E[ r^{2M-phi_a-phi_b} ], r=(1-g)/(1+g), M = max between a and b.
def brute(n,g,a,b):
    num=den=ref=cnt=0
    for st in itertools.product([1,-1],repeat=n):
        p=np.concatenate([[0],np.cumsum(st)])
        if p[-1]!=0 or p.max()>0: continue          # closed paths below the starting level, + outside
        stack=[]; pairs=[]
        for i,s in enumerate(st):
            if s==-1: stack.append(i)
            else: pairs.append((stack.pop(),i))
        z=0;c=0
        for fl in itertools.product([0,1],repeat=len(pairs)):
            sp=np.ones(n+1)
            for f,(i,j) in zip(fl,pairs):
                if f: sp[i+1:j+1]*=-1
            w=g**sum(fl); z+=w; c+=w*sp[a]*sp[b]
        num+=c; den+=z; M=p[a:b+1].max(); ref+=((1-g)/(1+g))**(2*M-p[a]-p[b]); cnt+=1
    return num/den,ref/cnt
print("stack model, enumeration of all paths and flips vs formula:"); 
for (n,g,a,b) in ((8,.3,2,6),(10,.15,1,8),(12,.5,4,9)): print("  n=%d g=%.2f: %.12f %.12f"%((n,g)+brute(n,g,a,b)))
# (2) Discrete Pitman: 2M-phi of a free walk is the walk conditioned to stay positive (u^2 du law). Memory in infinite time:
def mem(T,g,h=1.):
    r=(1-g)/(1+g); # law of u=2M-phi started at 0 after T steps: transition prob (u+2)/(2(u+1)) up, u/(2(u+1)) down
    N=T+2; q=np.zeros(N+1); q[0]=1; u=np.arange(N+1); up=(u+2)/(2*(u+1)); dn=u/(2*(u+1))
    for t in range(T): nq=np.zeros(N+1); nq[1:]+=(q*up)[:-1]; nq[:-1]+=(q*dn)[1:]; q=nq
    return (q*r**u).sum()
print("memory x T^{3/2} (stack model, g=0.2):",[round(mem(T,.2)*T**1.5,3) for T in (100,400,1600,6400)], " continuum value", None)
g=.2; b=-np.log((1-g)/(1+g)); print("   predicted constant 2*sqrt(2/pi)/(...)=",round(np.sqrt(2/np.pi)*sum((u+1)**2*np.exp(-b*u) for u in range(400))/1,3))
# (3) Matsumoto-Yor: throat length L=2 ln X, X=int e^phi / sqrt(e^phi0 e^phit) is by itself a diffusion. Test d/ds E[f(Z)] = E[Gf(Z)], Z=X/4C, s=t/4C
n=400000; ds=1e-3; B=np.zeros(n); A=np.zeros(n); rec={}
for k in range(1,2001):
    q=B+np.sqrt(ds)*rng.standard_normal(n); A+=ds*(np.exp(2*B)+np.exp(2*q)+4*np.exp(B+q)*np.exp(ds/4))/6; B=q
    if k in (980,1000,1020,1960,1980,2000): rec[k]=np.exp(-B)*A
def G(z,f1,f2): return .5*z*z*f2+(.5*z+kv(1,1/z)/kv(0,1/z))*f1
for k in (1000,1980):
    if k+20 in rec:
        z0,z,z1=rec[k-20],rec[k],rec[k+20]
        for name,f,f1,f2 in (("ln Z",np.log,lambda z:1/z,lambda z:-1/z**2),("1/(1+Z)",lambda z:1/(1+z),lambda z:-1/(1+z)**2,lambda z:2/(1+z)**3)):
            d=(f(z1)-f(z0))/(40*ds); print("length is a diffusion, s=%.2f, %-8s: change %.4f(%.4f)  generator %.4f"%(k*ds,name,d.mean(),d.std()/np.sqrt(n),G(z,f1(z),f2(z)).mean()))
