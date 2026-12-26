import numpy as np, sys, os, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import mpmath as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'checks')
from spectrum import rho; from alpha_exact import GW
def L(b): 
    x=np.geomspace(0.05,1.5,16); a=float(GW(b))/(1-1/b)
    return b,x.tolist(),[float(rho(0.5*t,b,45)[0]/(0.5*t)/a) for t in x]
def Rr(al):
    from schwarzian import GE
    t=np.logspace(-3,6,28); return al,t.tolist(),[float(-mp.log(GE(al,1.1*u)/GE(al,u))/mp.log(1.1)) for u in t]
if __name__=="__main__":
    if os.path.exists('fig_data.json'): l,r=json.load(open('fig_data.json'))
    else:
        with ProcessPoolExecutor(3) as ex: l=list(ex.map(L,[1.02,1.5,3.0])); r=list(ex.map(Rr,[0.3,1.0,1.5]))
    json.dump([l,r],open('fig_data.json','w'))
    ink,ink2,grid='#191919','#666666','#e6e6e6'; col=['#257de0','#f47230','#00b894']
    plt.rcParams.update({'font.size':9,'axes.edgecolor':ink2,'axes.labelcolor':ink,'xtick.color':ink2,'ytick.color':ink2,'text.color':ink,'mathtext.fontset':'cm'})
    f,a=plt.subplots(figsize=(4.2,2.9)); g,c=plt.subplots(figsize=(4.2,2.9))
    for (b,x,y),k,m in zip(l,col,['o','s','^']): a.loglog(x,y,color=k,lw=2,marker=m,ms=4,markevery=3,label=r'$b=%g\,r_s$'%b)
    x=np.geomspace(0.05,1.5,60); a.loglog(x,1+x**2,color=ink2,lw=1,ls='--',label=r'$1+\omega^2/\kappa^2$ (horizon limit)')
    a.axvline(1,color=ink2,lw=.8,ls=':'); a.text(0.94,0.83,r'$\omega=\kappa=2\pi T$',ha='right',color=ink2,fontsize=8)
    a.set_ylim(.75,60); a.set_xlabel(r'frequency $\omega/\kappa$'); a.set_ylabel(r'$J(\omega)$ / Ohmic law'); a.legend(frameon=False,fontsize=8,loc='upper left')
    a.set_yticks([1,3,10,30]); a.set_yticklabels(['1','3','10','30']); a.set_xticks([.05,.1,.3,1]); a.set_xticklabels(['0.05','0.1','0.3','1']); a.minorticks_off()
    for (al,t,p),k,m in zip(r,col,['o','s','^']): c.semilogx(t,p,color=k,lw=2,marker=m,ms=4,markevery=4,label=r'$\alpha=%g$'%al)
    c.axhline(2,color=ink2,lw=.8,ls=':'); c.text(1e6,2.05,'frozen above this line',ha='right',color=ink2,fontsize=8)
    c.text(1e6,1.24,r'$3/2$ for every $\alpha$',ha='right',color=ink2,fontsize=8)
    c.set_ylim(0.3,3.3); c.set_xlabel(r'time $E_b\tau$'); c.set_ylabel(r'local decay power $p$'); c.legend(frameon=False,fontsize=8,loc='upper right')
    for q in (a,c): q.grid(color=grid,lw=.6); q.set_axisbelow(True); [q.spines[s].set_visible(False) for s in ('top','right')]
    f.tight_layout(); f.savefig('fig_warm.pdf'); g.tight_layout(); g.savefig('fig_decay.pdf')
