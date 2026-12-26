import glob,collections,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=collections.defaultdict(list); tot=collections.defaultdict(lambda:[0,0]); st=collections.defaultdict(list)
for l in open('simulation/length_steady.out'):
    if l.startswith('#TL'): st[int(l.split()[1])].append(float(l.split()[3]))
for f in sorted(glob.glob('simulation/length_[12]*.out')):
    for l in open(f):
        if l.startswith('#TL'): _,T,L,c,n=l.split(); d[(int(T),int(float(L)//4))].append((float(L),float(c),float(n))); tot[(int(T),f)][0]+=float(c)*float(n); tot[(int(T),f)][1]+=float(n)
Ts=(32,128,512,1024); col=('#257de0','#f47230','#00b894','#7a52cc'); mk='os^D'; ink,ink2,grid='#191919','#666666','#e6e6e6'
plt.rcParams.update({'font.size':9,'axes.edgecolor':ink2,'axes.labelcolor':ink,'xtick.color':ink2,'ytick.color':ink2,'text.color':ink,'mathtext.fontset':'cm'})
f,(a,b)=plt.subplots(1,2,figsize=(6.6,2.9),sharey=True,gridspec_kw={'width_ratios':(1,1.5)})
for T,c,m in zip(Ts,col,mk):
    r=[]
    for (t,k),v in sorted(d.items()):
        if t!=T or k>13 or len(v)<5: continue
        v=np.array(v); w=v[:,2]/v[:,2].sum(); m0=(w*v[:,1]).sum(); r.append(((w*v[:,0]).sum(),m0,np.sqrt((w*w*(v[:,1]-m0)**2).sum()*len(v)/(len(v)-1))))
    r=np.array(r); x=np.array([z[0]/z[1] for (t,_),z in tot.items() if t==T]); a.errorbar([T],[x.mean()],[x.std(ddof=1)/len(x)**.5],fmt=m,color=c,ms=7,mec='white',mew=.8); q=np.array(st[T]); a.plot([T],[q.mean()],marker='_',color=ink2,ms=13,mew=2); print(T,'fluctuating %.3f(%.3f) steady %.3f'%(x.mean(),x.std(ddof=1)/len(x)**.5,q.mean()),' '.join('%.0f:%.3f(%.3f)'%tuple(z) for z in r))
    b.errorbar(r[:,0],r[:,1],r[:,2],fmt=m,color=c,ms=6,mec='white',mew=.8,elinewidth=1,label=r'$\tau=%d$'%T)
a.set_xscale('log',base=2); a.set_xticks(Ts); a.set_xticklabels(Ts); a.set_xlim(20,1700); a.set_ylim(0,.9); a.set_xlabel(r'time separation $\tau$'); a.set_ylabel(r'$\langle\sigma_z(\tau)\sigma_z(0)\rangle$'); b.set_xlabel(r'throat length $L$'); b.set_xlim(0,58); b.legend(frameon=False,fontsize=8)
a.text(150,.845,'steady clock',ha='center',color=ink2,fontsize=8); a.text(150,.60,'fluctuating throat',ha='center',color=ink2,fontsize=8); a.set_title('all lengths',fontsize=9); b.set_title('at given length',fontsize=9)
for q in (a,b): q.grid(color=grid,lw=.6); q.set_axisbelow(True); [q.spines[s].set_visible(False) for s in ('top','right')]
f.tight_layout(); f.savefig('fig_length.pdf'); f.savefig('fig_length.png',dpi=150)
