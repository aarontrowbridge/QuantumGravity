"""Alternating product W_n for random monotone f: check max_pi prod B^a <= W_n <= 16^{a(n/2-1)} max_pi prod B^a over non-crossing pairings (odd-even), and W_4=(sqrt(B12B34)+sqrt(B14B23))^{2a}."""
import numpy as np
rng=np.random.default_rng(1)
def pairings(l):
    if not l: yield []; return
    for k in range(1,len(l),2):
        for a in pairings(l[1:k]):
            for b in pairings(l[k+1:]): yield [(l[0],l[k])]+a+b
lo=hi=9e9; hi=0; e4=0
for n in (4,6,8,10):
    lo=9e9;hi=0
    for _ in range(4000):
        f=np.cumsum(rng.exponential(size=n)**rng.choice([1,4,8])); D=abs(f[:,None]-f[None,:]); W=0.
        for i in range(n):
            for j in range(i+1,n): W+=(-1)**(i+j)*2*np.log(D[i,j])
        m=max(sum(-2*np.log(D[i,j]) for i,j in p) for p in pairings(list(range(n)))); r=W-m; lo=min(lo,r);hi=max(hi,r)
        if n==4: e4=max(e4,abs(np.exp(W/2)-(1/(D[0,1]*D[2,3])+1/(D[0,3]*D[1,2])))/np.exp(W/2))
    print("n=%d: ln(W/max pairing) per alpha between %.4f and %.4f ; allowed 0 .. %.4f"%(n,lo,hi,(n/2-1)*np.log(16)))
print("four-event identity: largest relative error %.1e"%e4)
