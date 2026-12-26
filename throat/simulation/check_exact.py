"""(1) random-walk average of the two-flip weight vs exact Schwarzian integral at E=0.
(2) exact enumeration of all flip configurations on 8 sites, averaged over walks, vs the Monte Carlo."""
import numpy as np, itertools, subprocess, mpmath as mp
rng=np.random.default_rng(3)
def exact(al,C,t):
    n=(2*C)**(-2*al)/mp.pi**2/mp.gamma(2*al)
    return n*mp.quad(lambda s:s*mp.sinh(2*mp.pi*s)*abs(mp.gamma(al+1j*s))**4*mp.exp(-s*s*t/(2*C)),[0,al/2,al,2*al+mp.sqrt(C/t),2*al+4*mp.sqrt(C/t),2*al+12*mp.sqrt(C/t)+3])
def walks(n,steps,C,S): 
    d=rng.normal(size=(n,steps*S))*np.sqrt(1/(S*C)); p=np.concatenate([np.zeros((n,1)),np.cumsum(d,1)],1); e=np.exp(p)
    F=np.concatenate([np.zeros((n,1)),np.cumsum((e[:,1:]+e[:,:-1])/(2*S),1)],1); return p,F
print("alpha C t   walk-average  error   exact   (S=substeps)")
for al,C,t in [(0.5,1,1),(0.5,1,16),(1.5,1,1),(1.5,1,4),(1.5,1,16),(1.0,2,30)]:
    for S in (4,16):
        x=[]; 
        for _ in range(10):
            p,F=walks(20000,t,C,S); x.append(np.mean((np.exp(p[:,0]+p[:,-1])/F[:,-1]**2)**al))
        print(al,C,t,"%.6g %.2g %.6g S=%d"%(np.mean(x),np.std(x)/3,exact(al,C,t),S),flush=True)
def enum(M,al,C,y,S,nw):
    p,F=walks(nw,M-1,C,S) if C>0 else (np.zeros((1,M)),np.arange(M)[None]*1.0); S=S if C>0 else 1
    Z=n_=m_=0
    for r in range(0,M+1,2):
        for q in itertools.combinations(range(M),r):
            w=np.zeros(len(p))
            for i in range(r):
                for j in range(i+1,r): w+=(-1)**(i+j)*(2*np.log(F[:,q[j]*S]-F[:,q[i]*S])-p[:,q[i]*S]-p[:,q[j]*S])
            W=np.mean(np.exp(al*w))*y**r; sg=1;m=0
            for j in range(M-M//4):
                if j>=M//4: m+=sg
                if j in q: sg=-sg
            Z+=W;n_+=W*r;m_+=W*m/(M-2*(M//4))
    return m_/Z,n_/Z
print("alpha C y : enumeration m,n | Monte Carlo m err n err")
for al,C,y in [(0.5,1,0.7),(1.5,1,1.0),(1.5,-1,1.0),(1.0,0.5,1.5),(0.2,2,0.5)]:
    a=enum(8,al,C,y,4,40000); o=subprocess.run(["./gas","8","4",str(al),str(C),str(y),"100000","2000","5"],capture_output=True,text=True).stdout.split()
    print(al,C,y,": %.4f %.4f | %s %s %s %s"%(*a,o[4],o[5],o[8],o[9]),flush=True)
