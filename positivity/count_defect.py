"""Random discrete spectra: classify the poles of A=1/(pF), z=-p. Checks Theorem 1 (healthy iff c=0 and total weight <= K) and Theorem 2 (exactly one defect otherwise)."""
import random, numpy as np
from collections import Counter
random.seed(2); C=Counter(); mism=0
for trial in range(20000):
    n=random.randint(1,5); mu=sorted(random.uniform(.1,10) for _ in range(n)); w=[random.uniform(.01,1) for _ in range(n)]; K=random.uniform(.05,3); c=random.choice([0,0,random.uniform(-1,1)])
    P=np.poly1d([1.])
    for m in mu: P*=np.poly1d([-1,m])
    num=np.poly1d([c,K])*P
    for i in range(n):
        Q=np.poly1d([1.])
        for j in range(n):
            if j!=i: Q*=np.poly1d([-1,mu[j]])
        num+=np.poly1d([w[i],0])*Q
    pairs=ghost=tach_neg=tach_pos=0
    for z in np.roots(num.c):
        if abs(z.imag)>1e-6: pairs+=.5; continue
        z=z.real; dF=c+sum(a*m/(m-z)**2 for a,m in zip(w,mu)); rho=1/(z*dF)
        if z>0 and rho<0: ghost+=1
        if z<0 and rho<0: tach_neg+=1
        if z<0 and rho>0: tach_pos+=1
    healthy=(c==0 and sum(w)<=K); neg=pairs+ghost+tach_neg
    if healthy!=(neg==0 and tach_pos==0): mism+=1
    C[("healthy" if healthy else "sick","negative-type defects",neg,"tachyons of normal sign",tach_pos)]+=1
print("mismatches with the criterion:",mism)
for k,v in sorted(C.items(),key=str): print(v,k)
