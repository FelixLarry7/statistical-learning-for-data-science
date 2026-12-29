/* Learners for Pilot B, Chapter 19, Statistical Learning for Data Science.
   Nearest-neighbour means, random forests on binned predictors, and l1-penalised logistic regression.
   Build: gcc -O3 -march=native -fopenmp-simd -shared -fPIC -o libmsplearn.so msplearn.c msplasso.c -lm */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
/* ---- nearest neighbours. X: n x d, column major. T: n x m targets, row major. ok: 1 if a case may be a neighbour.
   cross=0: the case itself may be used and is then its own nearest neighbour; cross=1: neighbours come from other folds.
   ks: increasing list. out: nk x n x m. Returns the smallest number of neighbours found. */
int knn(const double*X,int n,int d,const double*T,int m,const int*ok,const int*fold,int cross,const int*ks,int nk,double*out){
 int K=ks[nk-1],low=n;double*D=malloc(K*sizeof(double)),*s=malloc(m*sizeof(double)),*q=malloc(n*sizeof(double));int*I=malloc(K*sizeof(int));
 for(int i=0;i<n;i++){int c=0;double cut=1e300;memset(q,0,n*sizeof(double));
  for(int l=0;l<d;l++){const double*x=X+(size_t)l*n;double z=x[i];
#pragma omp simd
   for(int j=0;j<n;j++){double e=x[j]-z;q[j]+=e*e;}}
  q[i]=-1;
  for(int j=0;j<n;j++){double v=q[j];if(v>=cut)continue;if(!ok[j]||(cross&&fold[j]==fold[i]))continue;
   int p=c<K?c++:K-1;while(p>0&&D[p-1]>v){D[p]=D[p-1];I[p]=I[p-1];p--;}D[p]=v;I[p]=j;if(c==K)cut=D[K-1];}
  if(c<low)low=c;memset(s,0,m*sizeof(double));int a=0;
  for(int k=0;k<nk;k++){int e=ks[k]<c?ks[k]:c;for(;a<e;a++)for(int l=0;l<m;l++)s[l]+=T[(size_t)I[a]*m+l];for(int l=0;l<m;l++)out[((size_t)k*n+i)*m+l]=s[l]/a;}}
 free(D);free(I);free(s);free(q);return low;}
/* ---- random forest. Xb: n x p bins (0..31), column major. idx: training cases. qi: cases to predict. out[k] for qi[k]. */
static inline uint64_t nx(uint64_t*s){uint64_t z=(*s+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
void forest(const uint8_t*Xb,int n,int p,const double*y,const int*idx,int nt,int B,int mtry,int leaf,uint64_t seed,const int*qi,int nq,double*out){
 int*id=malloc(nt*sizeof(int)),*tmp=malloc(nt*sizeof(int)),*fe=malloc(p*sizeof(int));int mx=2*nt+5;double*w=malloc(nt*sizeof(double)),*tw=malloc(nt*sizeof(double));
 int*F=malloc(mx*sizeof(int)),*C=malloc(mx*sizeof(int)),*Lc=malloc(mx*sizeof(int)),*St=malloc(mx*sizeof(int)),*En=malloc(mx*sizeof(int));double*V=malloc(mx*sizeof(double));
 struct{double s;int c;}H[32];double*inv=malloc((nt+1)*sizeof(double));for(int i=1;i<=nt;i++)inv[i]=1.0/i;memset(out,0,nq*sizeof(double));for(int j=0;j<p;j++)fe[j]=j;double my=0;for(int i=0;i<nt;i++)my+=y[idx[i]];my/=nt;
 for(int t=0;t<B;t++){for(int i=0;i<nt;i++){id[i]=idx[(uint32_t)((nx(&seed)>>32)*(uint64_t)nt>>32)];w[i]=y[id[i]]-my;}
  int nn=1;St[0]=0;En[0]=nt;
  for(int q=0;q<nn;q++){int a=St[q],b=En[q],c=b-a;double s=0;for(int i=a;i<b;i++)s+=w[i];V[q]=s/c;F[q]=-1;if(c<2*leaf)continue;
   double best=s*s/c+1e-10;int bf=-1,bc=0;
   for(int u=0;u<mtry;u++){int r=u+(int)((nx(&seed)>>32)*(uint64_t)(p-u)>>32),j=fe[r];fe[r]=fe[u];fe[u]=j;const uint8_t*x=Xb+(size_t)j*n;
    uint32_t used=0;for(int i=a;i<b;i++){int k=x[id[i]];if(used>>k&1){H[k].s+=w[i];H[k].c++;}else{used|=1u<<k;H[k].s=w[i];H[k].c=1;}}
    double sl=0;int cl=0;while(used){int k=__builtin_ctz(used);used&=used-1;sl+=H[k].s;cl+=H[k].c;if(cl<leaf)continue;if(c-cl<leaf)break;double g=sl*sl*inv[cl]+(s-sl)*(s-sl)*inv[c-cl];if(g>best){best=g;bf=j;bc=k;}}}
   if(bf<0)continue;const uint8_t*x=Xb+(size_t)bf*n;int l=a,r=0;for(int i=a;i<b;i++){int v=id[i];double z=w[i];if(x[v]<=bc){id[l]=v;w[l++]=z;}else{tmp[r]=v;tw[r++]=z;}}
   memcpy(id+l,tmp,r*sizeof(int));memcpy(w+l,tw,r*sizeof(double));F[q]=bf;C[q]=bc;Lc[q]=nn;St[nn]=a;En[nn]=l;St[nn+1]=l;En[nn+1]=b;nn+=2;}
  for(int i=0;i<nq;i++){int q=0,z=qi[i];while(F[q]>=0)q=Lc[q]+(Xb[(size_t)F[q]*n+z]>C[q]);out[i]+=V[q];}}
 for(int i=0;i<nq;i++)out[i]=my+out[i]/B;free(id);free(tmp);free(w);free(tw);free(fe);free(F);free(C);free(Lc);free(St);free(En);free(V);free(inv);}
/* ---- l1-penalised logistic regression along a decreasing path; unpenalised intercept; columns should be standardised.
   Criterion: mean negative log-likelihood + lam*||b||_1. Newton steps; each weighted lasso is solved from its Gram matrix.
   B: nl x (p+1), intercept last. Returns 0, or -1 without convergence. */
int logitl1(const double*X,const double*y,int n,int p,const double*lam,int nl,double tol,double*B){int q=p+1;
 double*b=calloc(q,sizeof(double)),*o=malloc(q*sizeof(double)),*e=malloc(n*sizeof(double)),*w=malloc(n*sizeof(double)),*z=malloc(n*sizeof(double));
 double*G=malloc((size_t)q*q*sizeof(double)),*c=malloc(q*sizeof(double)),*wx=malloc((size_t)n*q*sizeof(double)),*O=malloc(n*sizeof(double));int bad=0;
 for(int i=0;i<n;i++)O[i]=1;double my=0;for(int i=0;i<n;i++)my+=y[i];my/=n;b[p]=log(my/(1-my));for(int i=0;i<n;i++)e[i]=b[p];
#define COL(j) ((j)<p?X+(size_t)(j)*n:O)
 for(int k=0;k<nl;k++){int it;for(it=0;it<100;it++){memcpy(o,b,q*sizeof(double));
   for(int i=0;i<n;i++){double m=1/(1+exp(-e[i]));w[i]=m*(1-m);if(w[i]<1e-6)w[i]=1e-6;z[i]=y[i]-m;}
   for(int j=0;j<q;j++){const double*x=COL(j);double*v=wx+(size_t)j*n,s=0;
#pragma omp simd reduction(+:s)
     for(int i=0;i<n;i++){v[i]=w[i]*x[i];s+=z[i]*x[i];}
     c[j]=s/n;for(int l=0;l<=j;l++){const double*u=COL(l);double t=0;
#pragma omp simd reduction(+:t)
      for(int i=0;i<n;i++)t+=v[i]*u[i];
      G[(size_t)j*q+l]=G[(size_t)l*q+j]=t/n;}}
   for(int s=0;s<20000;s++){double mxd=0;for(int j=0;j<q;j++){double v=G[(size_t)j*q+j],t=c[j]+v*b[j],L=j<p?lam[k]:0,nb=t>L?(t-L)/v:(t<-L?(t+L)/v:0),d=nb-b[j];
     if(d!=0){b[j]=nb;const double*g=G+(size_t)j*q;for(int l=0;l<q;l++)c[l]-=d*g[l];if(fabs(d)>mxd)mxd=fabs(d);}}if(mxd<tol*.2)break;}
   for(int i=0;i<n;i++)e[i]=b[p];for(int j=0;j<p;j++)if(b[j]!=0){const double*x=X+(size_t)j*n;for(int i=0;i<n;i++)e[i]+=b[j]*x[i];}
   double mv=0;for(int j=0;j<q;j++)if(fabs(b[j]-o[j])>mv)mv=fabs(b[j]-o[j]);if(mv<tol)break;}
  if(it==100)bad=1;memcpy(B+(size_t)k*q,b,q*sizeof(double));}
 free(b);free(o);free(e);free(w);free(z);free(G);free(c);free(wx);free(O);return bad?-1:0;}
