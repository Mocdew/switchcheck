// Stand-in for the Rust core: same algorithm, same LLVM backend. Compiled only for this experiment.
#include <stdint.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#define GMAX 128
typedef struct { uint64_t s[4]; } rng_t;
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t nxt(rng_t*r){uint64_t*s=r->s,res=rotl(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rotl(s[3],45);return res;}
static inline double uni(rng_t*r){return (nxt(r)>>11)*0x1.0p-53;}
static void seed(rng_t*r,uint64_t x){for(int i=0;i<4;i++){x+=0x9e3779b97f4a7c15ULL;uint64_t z=x;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;r->s[i]=z^(z>>31);}}
static double gauss(rng_t*r){double u,v,q;do{u=2*uni(r)-1;v=2*uni(r)-1;q=u*u+v*v;}while(q>=1||q==0);return u*sqrt(-2*log(q)/q);}
static double gam(rng_t*r,double a){ if(a<1){double u=uni(r);return gam(r,a+1)*pow(u,1/a);} double d=a-1.0/3,c=1/sqrt(9*d);for(;;){double x=gauss(r),v=1+c*x;if(v<=0)continue;v=v*v*v;double u=uni(r);if(log(u)<0.5*x*x+d-d*v+d*log(v))return d*v;}}

// One future: start from counts (lose,same,win), continue until a side settles or nmax questions in total.
static int run(rng_t*r,const double*fu,const double*fd,const double*wu,const double*wd,int G,
               const double*su,const double*sd,int n0,int nmax,double pl,double pw,double thr,int look,int*when){
  double U[GMAX],D[GMAX];for(int g=0;g<G;g++){U[g]=su[g];D[g]=sd[g];}
  for(int n=n0+1;n<=nmax;n++){
    double u=uni(r);int o=u<pl?0:(u<pl+pw?2:1);
    const double*a=fu+o*G,*b=fd+o*G;double x=0,y=0;
    for(int g=0;g<G;g++){U[g]*=a[g];D[g]*=b[g];x+=wu[g]*U[g];y+=wd[g]*D[g];}
    if(n%look==0||n==nmax){ if(x>=thr){*when=n;return 1;} if(y>=thr){*when=n;return -1;} }
  }
  *when=nmax+1;return 0;
}
typedef struct{int a,b;uint64_t sd;const double*fu,*fd,*wu,*wd;int G;const double*su,*sdn;int n0,nmax;double pl,pw,thr;int look;const double*post;int*v,*w;double*tp;}job;
static void*work(void*p){job*j=p;for(int i=j->a;i<j->b;i++){rng_t r;seed(&r,j->sd*1000003ULL+i);double pl=j->pl,pw=j->pw;
  if(j->post){double x=gam(&r,j->post[0]),y=gam(&r,j->post[1]),z=gam(&r,j->post[2]),s=x+y+z;pl=x/s;pw=z/s;}
  if(j->tp){j->tp[2*i]=pl;j->tp[2*i+1]=pw;}
  j->v[i]=run(&r,j->fu,j->fd,j->wu,j->wd,j->G,j->su,j->sdn,j->n0,j->nmax,pl,pw,j->thr,j->look,&j->w[i]);}return 0;}
void sim(int reps,uint64_t sd,const double*fu,const double*fd,const double*wu,const double*wd,int G,const double*su,const double*sdn,
         int n0,int nmax,double pl,double pw,double thr,int look,const double*post,int threads,int*v,int*w,double*tp){
  pthread_t t[64];job j[64];for(int k=0;k<threads;k++){j[k]=(job){(int)((long)reps*k/threads),(int)((long)reps*(k+1)/threads),sd,fu,fd,wu,wd,G,su,sdn,n0,nmax,pl,pw,thr,look,post,v,w,tp};pthread_create(&t[k],0,work,&j[k]);}
  for(int k=0;k<threads;k++)pthread_join(t[k],0);
}
// Ordinary 95% t-style interval, re-checked every `look` questions from `first` on (what "rerun it with more questions" does)
void naive(int reps,uint64_t sd,int first,int look,int nmax,double pl,double pw,double bar,double z,int*v,int*w){
  for(int i=0;i<reps;i++){rng_t r;seed(&r,sd*7919ULL+i);long L=0,W=0;v[i]=0;w[i]=nmax+1;
    for(int n=1;n<=nmax;n++){double u=uni(&r);if(u<pl)L++;else if(u<pl+pw)W++;
      if(n>=first&&(n-first)%look==0){double m=(double)(W-L)/n,q=(double)(W+L)/n,s=sqrt((q-m*m)/n);
        if(m-z*s>bar){v[i]=1;w[i]=n;break;} if(m+z*s<bar){v[i]=-1;w[i]=n;break;}}}}
}
