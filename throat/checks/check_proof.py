# Checks of every identity and inequality used in the proof with a back-reacting clock (nearest-neighbour walk, step h)
import numpy as np, itertools
rng=np.random.default_rng(0)
def path(n,h): return h*np.concatenate([[0],np.cumsum(rng.choice([-1,1],n))])
def setup(ph,al,y,out=True):
    # cells: optional outer half lines (index 0,-1), lengths, coupling matrix K (cost of misalignment)
    l=np.exp((ph[1:]+ph[:-1])/2); x=np.concatenate([[0],np.cumsum(l)]); n=len(l); K=np.zeros((n+2,n+2))
    A=np.concatenate([[-np.inf],x[:-1],[x[-1]]]); B=np.concatenate([[0],x[1:],[np.inf]]); fp=np.exp(ph)
    for c in range(n+2):
        for d in range(c+1,n+2):
            if c==0 and d==n+1: continue
            w=A[d]-B[c]
            if d==c+1:
                u,v=B[c]-A[c],B[d]-A[d]; r=v if np.isinf(u) else (u if np.isinf(v) else u*v/(u+v)); k=al*np.log(r/fp[c])-np.log(y)
            else:
                u,v=B[c]-A[c],B[d]-A[d]; k=al*np.log1p(v/w) if np.isinf(u) else (al*np.log1p(u/w) if np.isinf(v) else al*np.log1p(u*v/(w*(u+v+w))))
            K[c,d]=K[d,c]=k
    return x,fp,K
def Wn(x,fp,ev,al,y):
    r=1.
    for i,a in enumerate(ev):
        r*=y*fp[a]**al
        for j in range(i): r*=abs(x[a]-x[ev[j]])**(2*al*(-1)**(i-j))
    return r
e1=e2=e3=0; bad=[0]*6; N=[0]*6
for tr in range(300):
    al=rng.uniform(.3,2.5); h=rng.uniform(.2,1.2); y=rng.uniform(.01,.9)*(.5*np.exp(-h/2))**al; n=int(rng.integers(6,30)); ph=path(n,h); x,fp,K=setup(ph,al,y)
    N[0]+=1; bad[0]+=K.min()<-1e-12                                    # all couplings nonnegative for y<=y0
    # (1) weight = exp(-cost of misaligned pairs), + outside
    m=2*int(rng.integers(1,4)); ev=np.sort(rng.choice(n+1,m,replace=False)); s=np.ones(n+2); 
    for a in ev: s[a+1:]*=-1
    cost=(K*(s[:,None]!=s[None,:])).sum()/2; e1=max(e1,abs(np.log(Wn(x,fp,ev,al,y))+cost))
    # (2) block cost = 2 alpha ln X - 2 ln y
    a,b=sorted(rng.choice(n+1,2,replace=False)); I=np.zeros(n+2,bool); I[a+1:b+1]=1
    e2=max(e2,abs(K[np.ix_(I,~I)].sum()-(2*al*np.log((x[b]-x[a])/np.sqrt(fp[a]*fp[b]))-2*np.log(y))))
    # (3) cut inside a finite word: sum across a site = alpha ln(L R/((L+R) f')) - ln y
    t=int(rng.integers(1,n)); L,R=x[t],x[n]-x[t]; e3=max(e3,abs(K[1:t+1,t+1:n+1].sum()-(al*np.log(L*R/((L+R)*fp[t]))-np.log(y))))
    # (4) replace a segment by another with the same endpoints: pairs across change by 0<=dK, sum<=alpha ln(w1/w2)
    a,b=sorted(rng.choice(n+1,2,replace=False)); w1=x[b]-x[a]; w2=w1*rng.uniform(.01,1)
    def cross(w,s=None):
        t=0; M=[]
        for c in range(a):
            u=x[c+1]-x[c]; g=x[a]-x[c+1]+w
            for d in range(b,n): v=x[d+1]-x[d]; q=g+x[d]-x[b]; M.append(al*np.log1p(u*v/(q*(u+v+q))))
        return np.array(M)
    c1,c2=cross(w1),cross(w2)
    if len(c1): N[1]+=1; bad[1]+=(c2-c1).min()<-1e-12 or (c2-c1).sum()>al*np.log(w1/w2)+1e-10
    # (5) insertion of a word at a site never raises the cost of the old pairs, and best orientation costs <= half the block cost
    i=int(rng.integers(0,n+1)); 
    q=int(rng.integers(1,6)); I_=h*np.concatenate([[0],np.cumsum(np.concatenate([np.ones(q),-np.ones(q)]))]); ph2=np.concatenate([ph[:i],ph[i]+I_,ph[i+1:]]); x2,fp2,K2=setup(ph2,al,y)
    old=np.r_[0:i+1,i+1+2*q:n+2+2*q]; new=np.arange(i+1,i+1+2*q); sp=rng.choice([-1,1],n+2); mis=(sp[:,None]!=sp[None,:])
    c_old=(K*mis).sum()/2; Ko=K2[np.ix_(old,old)]; c_new=(Ko*mis).sum()/2; N[2]+=1; bad[2]+=c_new>c_old+1e-9
    cr=[(K2[np.ix_(new,old)]*(sp[None,:]!=o)).sum() for o in (1,-1)]; J=2*al*np.log((x2[i+2*q]-x2[i])/fp[i])-2*np.log(y); N[3]+=1; bad[3]+=min(cr)>J/2+1e-9
print("weight = exp(-misalignment cost): max |difference| of logs %.1e"%e1); print("block cost = 2a ln X - 2 ln y: %.1e"%e2); print("cost across one site: %.1e"%e3)
print("violations: nonnegative couplings %d/%d, gap change %d/%d, insertion lowers old cost %d/%d, orientation half cost %d/%d"%(bad[0],N[0],bad[1],N[1],bad[2],N[2],bad[3],N[3]))
# Free noise at late times: crossing over non-crossing, four equally spaced times, alpha=1, C=1
def cross_ratio(T,al=1.,n=400000,dt=.05):
    k=int(round(T/dt)); num=den=nes=0
    for rep in range(6):
        p=np.zeros(n); F=[]; P=[p.copy()]
        for seg in range(3):
            f=np.zeros(n); top=0
            for s in range(k): q=p+np.sqrt(dt)*rng.standard_normal(n); f+=.5*dt*(np.exp(p)+np.exp(q)); p=q
            F.append(f); P.append(p.copy())
        f12,f23,f34=F; f13=f12+f23; f24=f23+f34; f14=f13+f34; g=np.exp(al*sum(P)); den+=(g/(f12*f34)**(2*al)).mean(); nes+=(g/(f14*f23)**(2*al)).mean(); num+=(g/(f13*f24)**(2*al)).mean()
    return num/den,num/nes
for T in (.1,1,4,16,64): print("T=%g: crossing/side-by-side %.4f, crossing/nested %.4f"%((T,)+cross_ratio(T,n=200000 if T>10 else 400000,dt=min(.05,T/40))),flush=True)
print("steady clock: 0.0625, 0.5625")
