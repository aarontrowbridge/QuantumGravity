"""Collect the runs, write the figure and the table. Runs of one size have equal length and get equal weights (weights by inverse variance would be biased: runs with a rare long pair have a lower mean and a larger error)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, os
FILES=('simulation/memory_steady_and_small.out','simulation/memory_blocks.out')
def load():
    d={}
    for fn in FILES:
        for l in open(fn):
            w=l.split(':')[-1].split()
            if len(w)<10: continue
            M,al,C,y=int(w[0]),float(w[1]),float(w[2]),float(w[3])
            if al!=1.5 or y!=.1: continue
            d.setdefault((C,M),[]).append((float(w[4]),float(w[5])))
    r={}
    for k,v in d.items():   # equal weights: runs of one size have equal length (rigid and M=64 runs: errors below 3e-4)
        v=np.array(v); n=len(v); m=v[:,0].mean(); e=np.sqrt((v[:,1]**2).sum())/n; sc=v[:,0].std(ddof=1)/n**.5 if n>1 else 0; r[k]=(m,max(e,sc),n)
    return r
pred={-1.:[.9681,.9678,.9677,.9677,.9676],.5:[.9379,.9155,.8748,.8430,.8001],.25:[.8971,.8401,.7399,.6665,.5752]}; S=[64,256,1024,2048,4096]
def fm(v): 
    m,e,_=v; k=4 if e<.00095 else 3; return "$%.*f(%d)$"%(k,m,max(1,round(e*10**k)))
if __name__=="__main__":
    r=load(); [print(k,"%.4f +- %.4f (%d runs)"%v) for k,v in sorted(r.items())]
    row=lambda C:" & ".join(fm(r[(C,M)]) if (C,M) in r else "--" for M in S); pr=lambda C:" & ".join("$%.3f$"%x for x in pred[C])
    open('simtable.tex','w').write("\\begin{table}[b]\\centering\\small\n\\caption{Simulated $\\langle\\sigma_z\\rangle$ in the central half of a window of $M$ sites, $\\alpha=1.5$, $y=0.1$, with the lowest-order prediction. The program flips whole blocks of spins; two to six runs per entry.}\\label{tab:sim}\n\\begin{tabular}{lccccc}\\toprule\n& $M=64$ & $256$ & $1024$ & $2048$ & $4096$\\\\\\midrule\nrigid geometry & "+row(-1.)+"\\\\\n$C=0.5$ & "+row(.5)+"\\\\\n\\quad predicted & "+pr(.5)+"\\\\\n$C=0.25$ & "+row(.25)+"\\\\\n\\quad predicted & "+pr(.25)+"\\\\\\bottomrule\n\\end{tabular}\\end{table}\n")
    ink,ink2,grid='#191919','#666666','#e6e6e6'; plt.rcParams.update({'font.size':9,'axes.edgecolor':ink2,'axes.labelcolor':ink,'xtick.color':ink2,'ytick.color':ink2,'text.color':ink,'mathtext.fontset':'cm'})
    f,a=plt.subplots(figsize=(5.4,3.1))
    for C,c,m,n in ((-1.,'#257de0','o','rigid geometry'),(.5,'#f47230','s','fluctuating throat, $C=0.5$'),(.25,'#00b894','^','fluctuating throat, $C=0.25$')):
        a.plot(S,pred[C],color=c,lw=2); x=[M for (q,M) in sorted(r) if q==C]; a.errorbar(x,[r[(C,M)][0] for M in x],[r[(C,M)][1] for M in x],fmt=m,color=c,ms=6,mec='white',mew=.8,elinewidth=1.2,label=n)
    a.plot([],[],color=ink2,lw=2,label='lowest-order prediction'); a.set_xscale('log',base=2); a.set_xticks(S); a.set_xticklabels(S); a.set_ylim(.5,1.0); a.set_xlabel('window $M$'); a.set_ylabel(r'$\langle\sigma_z\rangle$')
    a.grid(color=grid,lw=.6); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ('top','right')]; a.legend(frameon=False,fontsize=8,loc='lower left'); f.tight_layout(); f.savefig('fig_sim.pdf'); f.savefig('fig_sim.png',dpi=160)
