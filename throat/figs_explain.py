"""Explanatory figures. Paths are sampled, geodesics and trees are computed from them."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Ellipse, Arc
B,O,G,V='#257de0','#f47230','#00b894','#7a52cc'; ink,ink2,grid,pale='#191919','#666666','#e6e6e6','#f1f4f8'
plt.rcParams.update({'font.size':9,'axes.edgecolor':ink2,'axes.labelcolor':ink,'xtick.color':ink2,'ytick.color':ink2,'text.color':ink,'mathtext.fontset':'cm'})
def clean(a,keep=('left','bottom')): [a.spines[s].set_visible(s in keep) for s in ('top','right','left','bottom')]
def save(f,n): f.savefig(n+'.pdf',bbox_inches='tight',pad_inches=.03); f.savefig(n+'.png',dpi=130,bbox_inches='tight',pad_inches=.03); plt.close(f)
def walk(seed,n,C,dt=1.): r=np.random.default_rng(seed); return np.concatenate([[0],np.cumsum(r.standard_normal(n)*np.sqrt(dt/C))])

def setup():
    f,(a,b)=plt.subplots(1,2,figsize=(7.0,2.55),gridspec_kw={'width_ratios':(1.75,1)}); a.axis('off')
    x=np.linspace(0,10,500); r=.42+1.55*np.exp(-x/1.15); rng=np.random.default_rng(4); w=sum(rng.normal()*np.sin(k*x*.9+rng.uniform(0,6))/k for k in range(2,8))*.05*np.clip((x-2.5)/3,0,1)
    up,dn=r+w,-r+w; a.fill_between(x,dn,up,color=pale,lw=0); a.plot(x,up,color=ink,lw=1.3); a.plot(x,dn,color=ink,lw=1.3)
    a.plot([0,0],[-1.97,1.97],color=ink2,lw=3); a.text(-.18,0,'mirror',rotation=90,va='center',ha='right',color=ink2,fontsize=8)
    a.add_patch(Ellipse((10,w[-1]),.3,.84,color=ink)); a.text(10.35,w[-1],'horizon',va='center',color=ink2,fontsize=8)
    for y,k in ((.52,True),(-.52,False)): a.plot([1.0],[y],'o',ms=8,color=O if k else 'white',mec=O,mew=1.4)
    a.add_patch(FancyArrowPatch((1.18,.42),(1.18,-.42),arrowstyle='<->',mutation_scale=9,color=O,lw=1.2,connectionstyle='arc3,rad=-.45')); a.text(.13,.5,'$+1$',fontsize=9,ha='left',va='center'); a.text(.13,-.54,'$-1$',fontsize=9,ha='left',va='center')
    s=np.linspace(1.75,8.6,400); a.plot(s,.13*np.sin(s*5.2)*np.exp(-.02*s)+np.interp(s,x,w),color=B,lw=1.3); a.add_patch(FancyArrowPatch((8.5,np.interp(8.5,x,w)),(9.3,np.interp(9.3,x,w)),arrowstyle='->',mutation_scale=10,color=B,lw=1.3))
    a.text(6.2,1.05,'scalar waves carry away the record',color=B,fontsize=8,ha='center'); a.annotate('',(9.7,-.95),(3.1,-.95),arrowprops=dict(arrowstyle='<->',color=ink2,lw=.9)); a.text(6.4,-1.3,'long throat, shape fluctuates',ha='center',color=ink2,fontsize=8); a.set_xlim(-.7,11.5); a.set_ylim(-2.1,2.1)
    p=walk(33,240,.55,.05); t=np.arange(241)*.05; F=np.concatenate([[0],np.cumsum(.5*(np.exp(p[1:])+np.exp(p[:-1])))*.05]); F*=t[-1]/F[-1]
    b.plot(t,t,color=ink2,lw=1.5,ls='--'); b.plot(t,F,color=B,lw=2); b.plot([],[],color=ink2,lw=1.5,ls='--',label='steady clock'); b.legend([b.lines[1],b.lines[0]],['fluctuating','steady'],frameon=False,fontsize=8,loc='upper left' if F[120]<6 else 'lower right')
    b.set_xlabel(r'time far away $\tau$'); b.set_ylabel(r'time in the throat $f(\tau)$'); b.set_xticks([]); b.set_yticks([]); clean(b); f.tight_layout(w_pad=1.5); save(f,'fig_setup')

def geod(x1,z1,x2,z2,n=200):
    c=(x2**2+z2**2-x1**2-z1**2)/(2*(x2-x1)); R=np.hypot(x1-c,z1); t=np.linspace(np.arctan2(z1,x1-c),np.arctan2(z2,x2-c),n); return c+R*np.cos(t),R*np.sin(t)
def shortcut():
    n,dt=4000,.01
    for sd in range(3000):
        p=walk(sd,n,1.5,dt); i0=n//2; u=p[i0]+3.6; L=np.where(p[:i0]>=u)[0]; R=np.where(p[i0:]>=u)[0]
        if len(L)==0 or len(R)==0: continue
        i,j=L[-1],i0+R[0]
        if .5<(j-i)/n<.7 and i>.12*n and j<.88*n and p[max(0,i-300):i].max()-u<.7 and p[j:j+300].max()-u<.7: break
    t=np.arange(n+1)*dt; F=np.concatenate([[0],np.cumsum(.5*(np.exp(p[1:])+np.exp(p[:-1])))*dt]); X=(F[j]-F[i])/np.exp((p[i]+p[j])/2); D=t[j]-t[i]
    f=plt.figure(figsize=(7.2,2.75)); gs=f.add_gridspec(1,3,width_ratios=(1.15,1.25,.42),wspace=.22); a,b=f.add_subplot(gs[0]),f.add_subplot(gs[1]); c=f.add_subplot(gs[2],sharey=b)
    a.axvspan(t[i],t[j],color=pale,lw=0); a.plot(t,p,color=ink2,lw=.8); a.plot(t[i:j+1],p[i:j+1],color=B,lw=1.0); a.axhline(u,color=O,lw=1.2,ls='--'); a.plot([t[i],t[j]],[u,u],'o',color=O,ms=6,mec='white')
    a.plot([t[i0]],[p[i0]],'o',color=ink,ms=4.5,mec='white'); a.text(t[i0],p.min()-.75,'now',fontsize=8,ha='center',va='top'); a.plot([t[i0]]*2,[p.min()-.7,p[i0]],color=ink,lw=.7,ls=':'); a.text(t[i]-.5,u+.2,'$a$',ha='right',va='bottom'); a.text(t[j]+.5,u+.2,'$b$',va='bottom'); a.text((t[i]+t[j])/2,u+.15,'level',color=O,fontsize=8,ha='center',va='bottom')
    a.set_xlabel(r'time $\tau$'); a.set_ylabel(r'clock rate $\phi$'); a.set_xticks([]); a.set_yticks([]); a.set_ylim(p.min()-1.6,p.max()+.9); clean(a); a.set_title('a stretch below a level',fontsize=9)
    for q,x,z,tt,pad in ((b,t-t[i],np.ones(n+1),'steady clock',1.4),(c,(F-F[i])*np.exp(-u),np.exp(p-u),'fluctuating',.55)):
        w=x[j]-x[i]; m=(x>-pad)&(x<x[j]+pad); q.plot(x[m],np.log(z[m]),color=ink2,lw=.8); q.fill_between(x[m],-5,np.log(z[m]),color='#e3e7ec',lw=0); q.plot(x[i:j+1],np.log(z[i:j+1]),color=B,lw=1.2)
        gx,gz=geod(x[i],z[i],x[j],z[j]); q.plot(gx,np.log(gz),color=O,lw=2.2); q.plot([x[i],x[j]],[np.log(z[i]),np.log(z[j])],'o',color=O,ms=6,mec='white'); q.text(w/2,np.log(gz.max())+.16,'$L=%.1f$'%(2*np.log(w/np.sqrt(z[i]*z[j]))),ha='center',va='bottom',color=O); q.set_title(tt,fontsize=9); q.set_xticks([]); q.set_yticks([]); clean(q,('bottom',) if q is c else ('left','bottom'))
        q.text(x[i]-.12,.12,'$a$',ha='right',va='bottom'); q.text(x[j]+.12,.12,'$b$',va='bottom'); q.set_xlim(x[m].min(),x[m].max())
    b.set_ylim(-3.2,3.9); b.set_ylabel('depth in the throat (log)'); b.set_xlabel(r'throat time $f$'); c.set_xlabel(r'$f$'); print('shortcut: duration %.1f, steady L %.2f, fluctuating L %.2f, widths %.1f %.1f'%(D,2*np.log(D),2*np.log(X),D,X)); save(f,'fig_shortcut')

def tree():
    N=46; rng=np.random.default_rng(0); good=None
    for sd in range(4000):
        r=np.random.default_rng(sd); st=np.array([1]*(N//2-1)+[-1]*(N//2-1)); r.shuffle(st); q=np.concatenate([[0],np.cumsum(st)])[:-1]; st=np.roll(st,-int(np.argmin(q))); st=np.concatenate([[1],st,[-1]]); g=np.concatenate([[0],np.cumsum(st)])
        if g.min()>=0 and (g[1:-1]>0).all() and 7<=g.max()<=8:
            pk=[k for k in range(1,N) if g[k]>g[k-1] and g[k]>g[k+1]]
            if 7<=len(pk)<=9: good=g; break
    g=good; st=np.diff(g); stack=[]; par={0:None}; node=[0]; cur=0; kids={0:[]}; H={0:0}; edges={}
    for k,s in enumerate(st):
        if s>0: m=len(par); par[m]=cur; kids[m]=[]; kids[cur].append(m); H[m]=H[cur]+1; edges[m]=[k,None]; cur=m
        else: edges[cur][1]=k; cur=par[cur]
        node.append(cur)
    leaves=[]; X={}
    def lay(m):
        if not kids[m]: X[m]=len(leaves); leaves.append(m)
        else: [lay(c) for c in kids[m]]; X[m]=np.mean([X[c] for c in kids[m]])
    lay(0); size=lambda m:1+sum(size(c) for c in kids[m])
    cand=sorted((m for m in par if m and 3<=size(m)<=14),key=size,reverse=True); flips=[]
    for m in cand:
        if all(abs(H[m]-H[q])>=2 or abs(X[m]-X[q])>=2 for q in flips): flips.append(m)
        if len(flips)==4: break
    sp={0:1}; [sp.__setitem__(m,sp[par[m]]*(-1 if m in flips else 1)) for m in range(1,len(par))]
    f,(a,b)=plt.subplots(1,2,figsize=(7.0,2.7),gridspec_kw={'width_ratios':(1.5,1)}); col={1:B,-1:O}
    for k in range(N): m=node[k+1] if st[k]>0 else node[k]; a.plot([k,k+1],[-g[k],-g[k+1]],color=col[sp[m]],lw=2.2,solid_capstyle='round')
    for m in flips: k,l=edges[m]; h=-(H[m]-.5); a.plot([k+.5,l+.5],[h,h],color=ink2,lw=.9,ls=':'); a.plot([k+.5,l+.5],[h,h],'x',color=ink,ms=6,mew=1.6)
    for m in range(1,len(par)):
        q=par[m]; b.plot([X[q],X[m]],[-H[q],-H[m]],color=col[sp[m]],lw=2.6,solid_capstyle='round')
        if m in flips: b.plot([(X[q]+X[m])/2],[-(H[q]+H[m])/2],'x',color=ink,ms=7,mew=1.7)
    pa,pb=None,None; pk=[k for k in range(1,N) if g[k]>g[k-1] and g[k]>g[k+1]]; pa,pb=pk[1],pk[-2]
    anc=lambda m:[m]+(anc(par[m]) if par[m] is not None else []); A1,A2=anc(node[pa]),anc(node[pb]); com=next(q for q in A1 if q in A2); d=(H[node[pa]]-H[com])+(H[node[pb]]-H[com]); nf=sum(q in flips for q in A1[:A1.index(com)]+A2[:A2.index(com)])
    for k,l in ((pa,'$a$'),(pb,'$b$')): a.plot([k],[-g[k]],'o',color=ink,ms=6,mec='white'); a.text(k,-g[k]-.45,l,ha='center',va='top'); b.plot([X[node[k]]],[-g[k]],'o',color=ink,ms=6,mec='white'); b.text(X[node[k]],-g[k]-.45,l,ha='center',va='top')
    path=A1[:A1.index(com)+1]+A2[:A2.index(com)][::-1]; b.plot([X[q] for q in path],[-H[q] for q in path],color=ink,lw=7,alpha=.13,solid_capstyle='round',zorder=0)
    print('tree: d=%d steps, %d flips between a and b, spins %d %d'%(d,nf,sp[node[pa]],sp[node[pb]]))
    a.set_ylim(-g.max()-1.2,.6); b.set_ylim(-g.max()-1.2,.6); a.set_xlabel(r'time $\tau$'); a.set_ylabel(r'clock rate $\phi$'); a.set_xticks([]); a.set_yticks([]); clean(a); b.axis('off'); a.set_title('history in time',fontsize=9); b.set_title('the same history on the throat',fontsize=9); a.plot([],[],color=B,lw=2.2,label=r'$\sigma_z=+1$'); a.plot([],[],color=O,lw=2.2,label=r'$\sigma_z=-1$'); a.plot([],[],'x',color=ink,mew=1.6,label='event'); a.legend(frameon=False,fontsize=8,loc='lower left',ncol=1); f.tight_layout(); save(f,'fig_tree')

def chords():
    f=plt.figure(figsize=(7.2,2.35)); gl=f.add_gridspec(1,3,left=.0,right=.55,wspace=.12); gs=[None]*3+[f.add_gridspec(1,1,left=.66,right=.99,bottom=.2,top=.97)[0]]
    for k,(P,t,c) in enumerate((([(0,1),(2,3)],'side by side',B),([(0,3),(1,2)],'nested',G),([(0,2),(1,3)],'crossing',O))):
        a=f.add_subplot(gl[k]); a.plot([-.3,3.3],[0,0],color=ink2,lw=1)
        for i,j in P: s=np.linspace(0,np.pi,80); a.plot((i+j)/2+(j-i)/2*np.cos(s),(j-i)/2*np.sin(s),color=c,lw=2)
        a.plot(range(4),[0]*4,'o',color=ink,ms=4.5); [a.text(i,-.25,r'$t_%d$'%(i+1),ha='center',va='top',fontsize=9) for i in range(4)]; a.text(1.5,-1.05,t,ha='center',va='top',fontsize=9); a.set_xlim(-.5,3.5); a.set_ylim(-1.6,1.75); a.set_aspect('equal'); a.axis('off')
    a=f.add_subplot(gs[3]); T=[.1,1,4,16,64]; r1=[.5471,.4323,.2332,.0644,.0082]; r2=[.0615,.0538,.0376,.0148,.0027]
    a.loglog(T,r1,color=G,lw=2,marker='^',ms=6,mec='white'); a.loglog(T,r2,color=B,lw=2,marker='o',ms=6,mec='white'); a.text(.11,.66,'crossing / nested',color=G,fontsize=8,va='bottom'); a.text(.11,.075,'crossing / side by side',color=B,fontsize=8,va='bottom'); a.set_ylim(.0015,1.9); a.set_xlabel(r'spacing $\tau/C$'); a.set_ylabel('relative weight'); a.grid(color=grid,lw=.6); a.set_axisbelow(True); a.minorticks_off(); a.set_xticks([.1,1,10,100]); a.set_xticklabels(['0.1','1','10','100']); a.set_yticks([.01,.1,1]); a.set_yticklabels(['0.01','0.1','1']); clean(a); save(f,'fig_chords')

def segments():
    r=np.random.default_rng(11); S=[]
    def draw(lo,hi,dep):
        while True:
            w=[0]
            while w[-1]<1 and len(w)<=hi+1: w.append(w[-1]+r.choice([-1,1]))
            if w[-1]==1 and lo<=len(w)-1<=hi and min(w)<=-dep: return np.array(w)
    S=[draw(5,5,1),draw(7,9,2),draw(27,29,4),draw(5,7,1),draw(9,11,2)]
    f,(a,b)=plt.subplots(2,1,figsize=(6.6,3.7),sharex=True,gridspec_kw={"height_ratios":(1.25,1)}); tot=sum(len(s)-1 for s in S)
    for q,alt in ((a,False),(b,True)):
        x=0
        for k,s in enumerate(S):
            if alt and k==2: s=np.array([0,1])
            c=O if k==2 else (B if k%2==0 else V); q.plot(x+np.arange(len(s)),s+k,color=c,lw=1.9,solid_capstyle='round'); q.plot([x+len(s)-1],[s[-1]+k],'o',color=c,ms=4.5,mec='white')
            q.text(x+(len(s)-1)/2,k+1.25 if not (k==2 and not alt) else k+1.25,'$S_%d$'%(k+1) if not (alt and k==2) else r'$S^\circ$',color=c,ha='center',va='bottom',fontsize=9); x+=len(s)-1
        for k in range(6): q.axhline(k,color=grid,lw=.8,zorder=0)
        q.set_xlim(-1,tot+1); q.set_ylim(min(s.min()+k for k,s in enumerate(S))-.6 if not alt else -2.6,6.4); q.set_yticks(range(6)); q.set_ylabel('level'); q.set_xticks([]); clean(q)
    b.set_xlabel('time'); f.tight_layout(h_pad=.6); save(f,'fig_segments')
for g in (setup,shortcut,tree,chords,segments): g()
