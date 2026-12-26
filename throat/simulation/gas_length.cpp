#include <map>
#include <array>
// As gas.cpp, and records the correlation of the spin at two times by throat length (#TL) and tree distance (#TD); set TL=1 SW=4.
// phi=ln f' free random walk, variance dt/C; weight y^n prod_{i<j}[(F_j-F_i)^2/(f'_i f'_j)]^{alpha s_i s_j}; sigma=+1 outside window.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
using namespace std; typedef vector<double> V;
int M,S,N; double al,C,y,sd; bool grav; mt19937_64 g; normal_distribution<double> nd(0,1);
inline double U(){return uniform_real_distribution<double>(0,1)(g);}
V x,ph,ce; // x: unit normals (N-1); ph: path; ce: integral of e^phi over coarse cells (M-1)
vector<int> k; V sg; // kinks, segment integrals between consecutive kinks
void path(const V&x,V&p,V&c){ p[0]=0; for(int i=1;i<N;i++)p[i]=p[i-1]+sd*x[i-1]; double h=.5/S; static V e; e.resize(N); for(int i=0;i<N;i++)e[i]=exp(p[i]);
  for(int j=0;j<M-1;j++){double t=0; int b=j*S; for(int m=0;m<S;m++)t+=e[b+m]+e[b+m+1]; c[j]=h*t;} }
inline double seg(int a,int b,const V&c){double t=0;for(int j=a;j<b;j++)t+=c[j];return t;}
void segs(const vector<int>&q,const V&c,V&s){int n=q.size(); s.assign(max(0,n-1),0); for(int i=0;i+1<n;i++)s[i]=seg(q[i],q[i+1],c);}
double logW(const vector<int>&q,const V&p,const V&s){ int n=q.size(); double t=0; for(int i=0;i<n;i++){double f=0,pi=p[q[i]*S]; for(int j=i+1;j<n;j++){f+=s[j-1]; double w=2*log(f)-pi-p[q[j]*S]; t+=((i+j)&1)?-w:w;}} return al*t+n*log(y);}
// interaction of kink at position pos (list index i in sorted q) with all others; skip = index to leave out
double one(const vector<int>&q,const V&s,int i,int skip,const V&p){ int n=q.size(); double t=0,f=0,pi=p[q[i]*S]; for(int j=i+1;j<n;j++){f+=s[j-1]; if(j==skip)continue; double w=2*log(f)-pi-p[q[j]*S]; t+=((i+j)&1)?-w:w;} f=0; for(int j=i-1;j>=0;j--){f+=s[j]; if(j==skip)continue; double w=2*log(f)-pi-p[q[j]*S]; t+=((i+j)&1)?-w:w;} return al*t;}
void force(const V&p,const V&c,const V&s,V&fx){ // d logW / dx
  int n=k.size(); static V B,d,e; B.assign(n+1,0); d.assign(N,0);
  // B[m] = sum over pairs straddling segment m of 2 alpha s_i s_j / F_ij, accumulated from the far end so that no term exceeds 1/seg_m
  static V f; f.assign(n+1,0);
  for(int i=0;i<n;i++){ double t=0; for(int j=i+1;j<n;j++){t+=s[j-1]; f[j]=t; double u=((i+j)&1)?al:-al; d[k[i]*S]+=u; d[k[j]*S]+=u;}
    t=0; for(int j=n-1;j>i;j--){ t+=(((i+j)&1)?-2*al:2*al)/f[j]; B[j-1]+=t; } }
  double b=0; for(int i=0;i+1<n;i++){ b=B[i]; int a=k[i]*S,z=k[i+1]*S; double h=1.0/S; for(int l=a;l<=z;l++){double w=(l==a||l==z)?.5*h:h; d[l]+=b*w*exp(p[l]);} }
  double t=0; for(int l=N-1;l>=1;l--){t+=d[l]; fx[l-1]=sd*t;} }
int main(int c,char**v){ if(c<9){puts("M S alpha C y sweeps therm seed [eps]");return 1;}
  M=atoi(v[1]);S=atoi(v[2]);al=atof(v[3]);C=atof(v[4]);y=atof(v[5]);long sw=atol(v[6]),th=atol(v[7]);g.seed(atol(v[8])); double eps=c>9?atof(v[9]):.15;
  grav=C>0; if(!grav)S=1; N=(M-1)*S+1; sd=grav?sqrt(1.0/(S*C)):0; x.assign(N-1,0);ph.assign(N,0);ce.assign(M-1,1); if(grav&&c>10&&atoi(v[10])==1)for(auto&t:x)t=nd(g); path(x,ph,ce); if(c>10&&atoi(v[10])==2){k={M/8,M-M/8};segs(k,ce,sg);} // start flat; 10=1: free walk; 10=2: centre flipped
  double lw=0,H=0; V cum(M,0); for(int d=1;d<M;d++){H+=1.0/d;cum[d]=H;} auto drawd=[&](){double u=U()*H;return int(lower_bound(cum.begin()+1,cum.end(),u)-cum.begin());};
  const int NB=20; V bm(NB,0),bm2(NB,0),bn(NB,0),bv(NB,0),br(NB,0); vector<long> bc(NB,0); long aP=0,tP=0,aK=0,tK=0; int nk=max(20,M/2); vector<int> q; V s2,x2,p2(N),c2(M-1),mo(N-1),fx(N-1);
  if(getenv("GRAD")){ for(auto&t:x)t=nd(g); path(x,ph,ce); k.clear(); for(int j=3;j<M-2;j+=1+int(U()*M/8))k.push_back(j); if(k.size()&1)k.pop_back(); segs(k,ce,sg); force(ph,ce,sg,fx); double mx=0;
    for(int r=0;r<12;r++){int l=int(U()*(N-1)); double h=1e-4,o=x[l]; x2=x; x2[l]=o+h; path(x2,p2,c2); segs(k,c2,s2); double a=logW(k,p2,s2); x2[l]=o-h; path(x2,p2,c2); segs(k,c2,s2); double b=logW(k,p2,s2); mx=max(mx,fabs((a-b)/2/h-fx[l]));}
    printf("gradient check, %zu flips: largest error %.2e\n",k.size(),mx); return 0; }
  for(long s=-th;s<sw;s++){ if(s==0){aP=tP=aK=tK=0;}
    for(int r=0;r<nk;r++){ double u=U(); int n=k.size(); tK++;
      if(u<.35){ int j=int(U()*M),d=drawd(),e=j+d; if(e>=M)continue; auto it=lower_bound(k.begin(),k.end(),j); if(it!=k.end()&&*it<=e)continue; int pos=it-k.begin(); q=k; q.insert(q.begin()+pos,{j,e});
        s2=sg; V ins; if(pos>0)ins.push_back(seg(q[pos-1],j,ce)); ins.push_back(seg(j,e,ce)); if(pos<n)ins.push_back(seg(e,q[pos+2],ce)); if(pos>0&&pos<n){s2[pos-1]=ins[0]; s2.insert(s2.begin()+pos,ins.begin()+1,ins.end());} else if(pos==0) s2.insert(s2.begin(),ins.begin(),ins.end()); else s2.insert(s2.end(),ins.begin(),ins.end());
        double dl=2*log(y)+one(q,s2,pos,-1,ph)+one(q,s2,pos+1,pos,ph); if(log(U())<dl+log((double)M*H*d/(n+1))){k.swap(q);sg.swap(s2);lw+=dl;aK++;}
      } else if(u<.7){ if(n<2)continue; int pos=int(U()*(n-1)),d=k[pos+1]-k[pos]; double dl=-2*log(y)-one(k,sg,pos,-1,ph)-one(k,sg,pos+1,pos,ph);
        if(log(U())<dl-log((double)M*H*d/(n-1))){ k.erase(k.begin()+pos,k.begin()+pos+2); if(n==2)sg.clear(); else if(pos==0)sg.erase(sg.begin(),sg.begin()+2); else if(pos==n-2)sg.erase(sg.end()-2,sg.end()); else {sg[pos-1]+=sg[pos]+sg[pos+1]; sg.erase(sg.begin()+pos,sg.begin()+pos+2);} lw+=dl;aK++;}
      } else { if(!n)continue; int i=int(U()*n),d=drawd(); if(U()<.5)d=-d; int e=k[i]+d; if(e<0||e>=M||(i&&e<=k[i-1])||(i<n-1&&e>=k[i+1]))continue; double o=one(k,sg,i,-1,ph); q=k;s2=sg;q[i]=e; if(i)s2[i-1]=seg(q[i-1],e,ce); if(i<n-1)s2[i]=seg(e,q[i+1],ce); double w=one(q,s2,i,-1,ph); if(log(U())<w-o){k.swap(q);sg.swap(s2);lw+=w-o;aK++;} }
    }
    // non-local move: insert or remove ANY two flips, interior flips kept (their charges change sign)
    segs(k,ce,sg); lw=logW(k,ph,sg); static long aL=0,tL=0; int nl=max(8,min(60,4000000/(int)(100+k.size()*k.size()*4)));
    for(int r=0;r<nl;r++){ int n=k.size(); tL++; double A;
      if(U()<.5){ int j=int(U()*M),d=drawd(),e=j+d; if(e>=M||binary_search(k.begin(),k.end(),j)||binary_search(k.begin(),k.end(),e))continue; q=k; q.insert(lower_bound(q.begin(),q.end(),j),j); q.insert(lower_bound(q.begin(),q.end(),e),e); A=log((double)M*H*d*2/((n+1.)*(n+2.))); }
      else { if(n<2)continue; int i=int(U()*n),j=int(U()*(n-1)); if(j>=i)j++; if(i>j)swap(i,j); int d=k[j]-k[i]; q=k; q.erase(q.begin()+j); q.erase(q.begin()+i); A=-log((double)M*H*d*2/((double)n*(n-1.))); }
      segs(q,ce,s2); double w=logW(q,ph,s2); if(log(U())<A+w-lw){k.swap(q);sg.swap(s2);lw=w;aL++;} }
    if(s==sw-1) fprintf(stderr,"nonlocal acceptance %.4f\n",(double)aL/tL);
    static int tl=getenv("TL")?1:0; static map<pair<int,int>,array<double,3>> H,H2; static V Fc; static vector<int> S1; static int taus[4]={32,128,512,1024};
    if(tl&&s>1500&&s%4==0){ Fc.assign(M,0); for(int j=0;j<M-1;j++)Fc[j+1]=Fc[j]+ce[j]; S1.assign(M+1,1); {int z=1;size_t i=0;for(int c=1;c<=M;c++){if(i<k.size()&&k[i]==c-1){z=-z;i++;}S1[c]=z;}}
      for(int q=0;q<4;q++){int T=taus[q]; if(T>M/2)continue; for(int a=M/8;a+T<7*M/8;a+=M/64){int b=a+T; double mx=max(ph[a*S],ph[b*S]),FF=0; for(int j=a;j<b;j++)FF+=ce[j]; double L=2*log(FF)-ph[a*S]-ph[b*S]; (void)mx; double mm=-1e300; for(int j=a*S;j<=b*S;j++)mm=max(mm,ph[j]); double dd=2*mm-ph[a*S]-ph[b*S]; {auto&g2=H2[{T,(int)floor(dd/4)}]; g2[0]++; g2[1]+=S1[a+1]*S1[b+1]; g2[2]+=dd;} auto&h=H[{T,(int)floor(L/4)}]; h[0]++; h[1]+=S1[a+1]*S1[b+1]; h[2]+=L; } } }
    if(tl&&s==sw-1) for(auto&t:H2) if(t.second[0]>400) printf("#TD %d %.2f %.4f %.0f\n",t.first.first,t.second[2]/t.second[0],t.second[1]/t.second[0],t.second[0]);
    if(tl&&s==sw-1) for(auto&t:H) if(t.second[0]>400) printf("#TL %d %.2f %.4f %.0f\n",t.first.first,t.second[2]/t.second[0],t.second[1]/t.second[0],t.second[0]);
    static int every=getenv("SW")?atoi(getenv("SW")):0;
    if(every&&s%every==0){ // Swendsen-Wang. K_ab=alpha ln(1+uv/(w(u+v+w))), neighbours: K=alpha(ln(uv/(u+v))-phi_j)-ln y (may be <0: freeze unequal pairs)
      static vector<int> par,sp; static V Fc; int n=M+1; par.resize(n); sp.assign(n,1); for(int i=0;i<n;i++)par[i]=i; { int z=1; size_t i=0; for(int c=1;c<n;c++){ if(i<k.size()&&k[i]==c-1){z=-z;i++;} sp[c]=z; } }
      auto root=[&](int i){while(par[i]!=i){par[i]=par[par[i]];i=par[i];}return i;}; auto join=[&](int i,int j){i=root(i);j=root(j);if(i!=j)par[max(i,j)]=min(i,j);};
      static unsigned long long X=g(); auto fr=[&](){X^=X<<13;X^=X>>7;X^=X<<17;return (X>>11)*1.1102230246251565e-16;};
      for(int i=0;i<n;i++){ double u=i?ce[i-1]:0; bool ui=(i==0); double w=0; for(int j=i+1;j<n;j++){ bool vi=(j==n-1); double v=vi?0:ce[j-1]; double x;
          if(j==i+1){ double r=ui?(vi?1e300:v):(vi?u:u*v/(u+v)); double K=al*(log(r)-ph[(j-1)*S])-log(y); bool eq=sp[i]==sp[j]; if(K>0?(eq&&fr()<-expm1(-K)):(!eq&&fr()<-expm1(K)))join(i,j); }
          else if(sp[i]==sp[j]){ x=ui?(vi?0:v/w):(vi?u/w:u/w*(v/(u+v+w))); if(ui&&vi)x=0; double pr=x<1e-4?al*x*(1-.5*(al+1)*x):-expm1(-al*log1p(x)); if(fr()<pr)join(i,j); }
          if(!vi)w+=v; } }
      join(0,n-1); static vector<int> fl; fl.assign(n,0); int r0=root(0); for(int i=0;i<n;i++) if(par[i]==i) fl[i]=(i==r0)?0:(fr()<.5); q.clear(); int z=1; for(int c=1;c<n;c++){ int t=fl[root(c)]?-sp[c]:sp[c]; if(t!=z){q.push_back(c-1);z=t;} }
      k=q; segs(k,ce,sg); lw=logW(k,ph,sg); }
    if(grav) for(int r=0;r<2;r++){ tP++; double e=eps*(.3+.7*U()); int L=1+int(U()*min(60.,1.6/e)*1.0); x2=x; for(auto&t:mo)t=nd(g); double H0=-lw; for(double t:mo)H0+=.5*t*t; for(double t:x)H0+=.5*t*t;
      p2=ph;c2=ce;s2=sg; force(p2,c2,s2,fx); double co=cos(e),si=sin(e); for(int l=0;l<N-1;l++)mo[l]+=.5*e*fx[l];
      for(int m=0;m<L;m++){ for(int l=0;l<N-1;l++){double a=x2[l],b=mo[l]; x2[l]=co*a+si*b; mo[l]=co*b-si*a;} path(x2,p2,c2); segs(k,c2,s2); force(p2,c2,s2,fx); double w=(m==L-1)?.5*e:e; for(int l=0;l<N-1;l++)mo[l]+=w*fx[l]; }
      double w=logW(k,p2,s2),H1=-w; for(double t:mo)H1+=.5*t*t; for(double t:x2)H1+=.5*t*t; bool ok=log(U())<H0-H1; if(s<0) eps=min(.6,max(1e-3,eps*(ok?1.03:.90))); if(ok){x.swap(x2);ph.swap(p2);ce.swap(c2);sg.swap(s2);lw=w;aP++;} }
    if(s>=0){ int a=M/4,b=M-M/4; double m=0; int z=1; size_t i=0; for(int j=0;j<b;j++){ if(j>=a)m+=z; while(i<k.size()&&k[i]==j){z=-z;i++;} } m/=(b-a);
      int B=min<long>(NB-1,s*NB/sw); bm[B]+=m;bm2[B]+=m*m;bn[B]+=k.size();bc[B]++; if(grav){double e=ph[N-1]-ph[0]; bv[B]+=e*e*C/(M-1); e=ph[3*N/4]-ph[N/4]; br[B]+=e*e*C/((M-1)*.5);} }
  }
  if(getenv("TS")){printf("#blocks");for(int i=0;i<NB;i++)printf(" %.3f",bm[i]/bc[i]);printf("\n");}
  auto st=[&](V&t){double m=0,e=0;for(int i=0;i<NB;i++)m+=t[i]/bc[i];m/=NB;for(int i=0;i<NB;i++)e+=pow(t[i]/bc[i]-m,2);printf(" %.5f %.5f",m,sqrt(e/NB/(NB-1)));};
  printf("%d %g %g %g ",M,al,C,y); st(bm);st(bm2);st(bn);st(bv);st(br); printf("  acc %.3f %.3f eps %.3f\n",(double)aK/tK,tP?(double)aP/tP:0.,eps);
}
