import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
L=1.0; p=np.logspace(-2,3,500); fig,ax=plt.subplots(1,2,figsize=(7.4,2.9))
Fex=lambda a: 1-a*p*np.log(1+L/p)
def gauss(a,n):
    x,w=np.polynomial.legendre.leggauss(n); m=(x+1)/2; w=w/2*a; return 1-sum(wi*p/(p+mi) for wi,mi in zip(w,m))
for a,c in((.5,'#0f766e'),(.95,'#164480'),(1.05,'#b03030')):
    ax[0].semilogx(p,Fex(a),color=c,lw=2)
ax[0].axhline(0,color='k',lw=.7); ax[0].set_ylim(-.26,1.08)
for y,s,c in((.55,'weight 0.5','#0f766e'),(.15,'0.95','#164480'),(-.2,'1.05: tachyon','#b03030')): ax[0].text(28,y,s,color=c,fontsize=8.5)
ax[0].set_xlabel(r'$p$ (units of $\Lambda^2$)'); ax[0].set_ylabel(r'$G_{\rm N}F(p)$')
a=.95
for n,c in((2,'#94a3b8'),(4,'#64748b'),(8,'#334155'),(16,'#0f172a')):
    ax[1].loglog(p,np.maximum(abs(gauss(a,n)/Fex(a)-1),1e-16),color=c,lw=1.6,label=f'{n} modes')
ax[1].set_ylim(1e-12,1); ax[1].set_xlabel(r'$p$ (units of $\Lambda^2$)'); ax[1].set_ylabel('relative error of the closure'); ax[1].legend(fontsize=7.5,frameon=False)
for x in ax:
    for s in('top','right'): x.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig('fig_health.pdf')
print({n:float(np.max(abs(gauss(.95,n)/Fex(.95)-1))) for n in(2,4,8,16)})
