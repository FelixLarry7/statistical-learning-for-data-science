/* Lasso and elastic-net paths by coordinate descent with covariance updates.
   Criterion: (1/2n)||y-Xb||^2 + lam*( rho*||b||_1 + (1-rho)/2*||b||_2^2 ), no intercept.
   Statistical Learning for Data Science, Chapter 10, Pilot A. Build: gcc -O3 -march=native -fopenmp-simd -shared -fPIC */
#include <stdlib.h>
#include <math.h>
#include <string.h>
static inline double dot(const double*a,const double*b,int n){double s=0;
#pragma omp simd reduction(+:s)
 for(int i=0;i<n;i++)s+=a[i]*b[i];
 return s;}
static inline double soft(double z,double t){return z>t?z-t:(z<-t?z+t:0.0);}
/* X: n x p, column major. B: nl x p output (may be NULL if Xv given). skip: column barred from the model (-1 none).
   If Xv (nv x p, column major) and yv given, squared validation error is added to err[nl]. Returns total sweeps, or -1. */
long path(const double*X,const double*y,int n,int p,const double*lam,int nl,double rho,double tol,int maxit,int skip,
          double*B,const double*Xv,const double*yv,int nv,double*err){
 double*xy=malloc(p*sizeof(double)),*g=malloc(p*sizeof(double)),*b=calloc(p,sizeof(double)),*r=malloc(n*sizeof(double));
 double*q=malloc(p*sizeof(double)),*G=NULL,*pv=nv?malloc(nv*sizeof(double)):NULL;int*W=malloc(p*sizeof(int)),*pos=malloc(p*sizeof(int));
 int m=0,cap=64;long sweeps=0;int bad=0;G=malloc((size_t)cap*cap*sizeof(double));
 for(int j=0;j<p;j++){xy[j]=dot(X+(size_t)j*n,y,n)/n;g[j]=xy[j];pos[j]=-1;}
 double prev=lam[0];
 for(int k=0;k<nl;k++){double L=lam[k],t=rho*L,e=(1-rho)*L,scr=rho*(2*L-prev);prev=L;if(scr>t)scr=t;int first=1;
  for(int round=0;round<200;round++){int added=0;
   for(int j=0;j<p;j++){if(pos[j]>=0||j==skip)continue;if(fabs(g[j])<=(first?scr:t*(1+1e-12)))continue;
     if(m==cap){int nc=cap*2>p?p:cap*2;double*H=malloc((size_t)nc*nc*sizeof(double));for(int a=0;a<m;a++)memcpy(H+(size_t)a*nc,G+(size_t)a*cap,m*sizeof(double));free(G);G=H;cap=nc;}
     for(int a=0;a<m;a++){double d=dot(X+(size_t)j*n,X+(size_t)W[a]*n,n)/n;G[(size_t)m*cap+a]=d;G[(size_t)a*cap+m]=d;}
     G[(size_t)m*cap+m]=dot(X+(size_t)j*n,X+(size_t)j*n,n)/n;W[m]=j;pos[j]=m;m++;added++;}
   if(!added&&!first)break;first=0;
   for(int a=0;a<m;a++){double s=xy[W[a]];const double*Ga=G+(size_t)a*cap;for(int c=0;c<m;c++)s-=Ga[c]*b[W[c]];q[a]=s;}
   int full=1,it=0;
   while(1){double mx=0;sweeps++;if(++it>maxit){bad=1;break;}
    for(int a=0;a<m;a++){int j=W[a];if(!full&&b[j]==0)continue;const double*Ga=G+(size_t)a*cap;double v=Ga[a];
      double nb=soft(q[a]+v*b[j],t)/(v+e),d=nb-b[j];if(d!=0){b[j]=nb;
#pragma GCC ivdep
        for(int c=0;c<m;c++)q[c]-=d*Ga[c];double w=fabs(d)*sqrt(v);if(w>mx)mx=w;}}
    if(mx<tol){if(full)break;full=1;}else full=0;}
   memcpy(r,y,n*sizeof(double));
   for(int a=0;a<m;a++){double bj=b[W[a]];if(bj==0)continue;const double*x=X+(size_t)W[a]*n;for(int i=0;i<n;i++)r[i]-=bj*x[i];}
   for(int j=0;j<p;j++)g[j]=dot(X+(size_t)j*n,r,n)/n;}
  if(B)memcpy(B+(size_t)k*p,b,p*sizeof(double));
  if(nv){for(int i=0;i<nv;i++)pv[i]=yv[i];for(int a=0;a<m;a++){double bj=b[W[a]];if(bj==0)continue;const double*x=Xv+(size_t)W[a]*nv;for(int i=0;i<nv;i++)pv[i]-=bj*x[i];}
   double s=0;for(int i=0;i<nv;i++)s+=pv[i]*pv[i];err[k]+=s;}}
 free(xy);free(g);free(b);free(r);free(q);free(G);free(W);free(pos);if(pv)free(pv);return bad?-1:sweeps;}
/* K-fold squared prediction error along the path */
long cv(const double*X,const double*y,int n,int p,const int*fold,int K,const double*lam,int nl,double rho,double tol,int maxit,double*err){
 double*A=malloc((size_t)n*p*sizeof(double)),*V=malloc((size_t)n*p*sizeof(double)),*a=malloc(n*sizeof(double)),*w=malloc(n*sizeof(double));long tot=0;
 memset(err,0,nl*sizeof(double));
 for(int f=0;f<K;f++){int nt=0,nv=0;for(int i=0;i<n;i++)if(fold[i]==f)w[nv++]=y[i];else a[nt++]=y[i];
  for(int j=0;j<p;j++){const double*x=X+(size_t)j*n;double*t=A+(size_t)j*nt,*v=V+(size_t)j*nv;for(int i=0;i<n;i++)if(fold[i]==f)*v++=x[i];else*t++=x[i];}
  long s=path(A,a,nt,p,lam,nl,rho,tol,maxit,-1,NULL,V,w,nv,err);if(s<0)tot=-1;else if(tot>=0)tot+=s;}
 for(int k=0;k<nl;k++)err[k]/=n;free(A);free(V);free(a);free(w);return tot;}
