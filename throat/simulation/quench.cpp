// Flip gas on a FIXED clock path (drawn from the free walk). Swendsen-Wang only. + outside window of M cells.
// args: M S alpha C y paths sweeps seed.  Output: path-averaged centre magnetization m, and m binned by the depth
// N = min(max_left phi, max_right phi) - phi(centre)  (number of levels that can close around the centre)
#include <bits/stdc++.h>
using namespace std; typedef vector<double> V;
int main(int c,char**v){int M=atoi(v[1]),S=atoi(v[2]);double al=atof(v[3]),C=atof(v[4]),y=atof(v[5]);int P=atoi(v[6]),W=atoi(v[7]);mt19937_64 g(atoi(v[8]));normal_distribution<double> nd;
 unsigned long long X=g();auto fr=[&](){X^=X<<13;X^=X>>7;X^=X<<17;return (X>>11)*1.1102230246251565e-16;};
 int n=M+1;V all,dep;double ms=0,m2=0;map<int,array<double,3>> bin;
 for(int p=0;p<P;p++){int N=(M-1)*S+1;V ph(N,0);double sd=C>0?sqrt(1/(S*C)):0;for(int i=1;i<N;i++)ph[i]=ph[i-1]+sd*nd(g);
  V ce(M-1,0);for(int j=0;j<M-1;j++){double s=.5*(exp(ph[j*S])+exp(ph[(j+1)*S]));for(int i=1;i<S;i++)s+=exp(ph[j*S+i]);ce[j]=s/S;}
  int mid=(M-1)/2*S;double a=-1e9,b=-1e9;for(int i=0;i<mid;i++)a=max(a,ph[i]);for(int i=mid;i<N;i++)b=max(b,ph[i]);double d=min(a,b)-ph[mid];
  vector<int> sp(n,1),par(n),fl(n);V nb(n);for(int j=1;j<n;j++){double u=j-1?ce[j-2]:0,w=j<n-1?ce[j-1]:0;bool ui=j==1,vi=j==n-1;double r=ui?w:(vi?u:u*w/(u+w));nb[j]=al*(log(r)-ph[(j-1)*S])-log(y);}
  auto root=[&](int i){while(par[i]!=i){par[i]=par[par[i]];i=par[i];}return i;};
  double acc=0;int cnt=0,B=W/5;int o=M/2; // cell containing centre
  for(int s=0;s<W;s++){for(int i=0;i<n;i++)par[i]=i;
   auto join=[&](int i,int j){i=root(i);j=root(j);if(i!=j)par[max(i,j)]=min(i,j);};
   for(int i=0;i<n;i++){bool ui=!i;double u=ui?0:ce[i-1],w=0;for(int j=i+1;j<n;j++){bool vi=j==n-1;double q=vi?0:ce[j-1];
     if(j==i+1){bool e=sp[i]==sp[j];double K=nb[j];if(K>0?(e&&fr()<-expm1(-K)):(!e&&fr()<-expm1(K)))join(i,j);}
     else if(sp[i]==sp[j]&&!(ui&&vi)){double x=ui?q/w:(vi?u/w:u/w*(q/(u+q+w)));double t=fr();if(t<al*x){double pr=x<1e-4?al*x*(1-.5*(al+1)*x):-expm1(-al*log1p(x));if(t<pr)join(i,j);}}
     w+=q;}}
   join(0,n-1);int r0=root(0);for(int i=0;i<n;i++)if(par[i]==i)fl[i]=(i==r0)?0:(fr()<.5);for(int i=0;i<n;i++)if(fl[root(i)])sp[i]=-sp[i];
   if(s>=B){acc+=sp[o];cnt++;}}
  double m=acc/cnt;ms+=m;m2+=m*m;auto&z=bin[(int)floor(d/2)];z[0]++;z[1]+=m;z[2]+=m*m;}
 double m=ms/P,e=sqrt((m2/P-m*m)/P);printf("%d %g %g %g  m %.4f %.4f  m*sqrt(M) %.3f |",M,al,C,y,m,e,m*sqrt(M));for(auto&t:bin)if(t.second[0]>3)printf(" [%d-%d] %.2f(%.0f)",2*t.first,2*t.first+2,t.second[1]/t.second[0],t.second[0]);puts("");}
