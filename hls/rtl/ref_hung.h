// Hungarian, as the paper runs it: scipy 1.17 linear_sum_assignment (Crouse's shortest augmenting paths, with its tie rules)
// on cost = -value, zero cells cost (max + 1) * N, active rows only. warm = 1 keeps the duals from one matching to the next.
#pragma once
#include "ref.h"
struct HStat{long iters=0,hops=0,maxit=0;};
inline Dec ref_hung(Mat M,int warm,HStat*st=nullptr){ Dec D; const long INF=1L<<50; std::vector<long> u(N,0),v(N,0); long big=0;
  for(;;){ int mx=0; for(int x:M)mx=std::max(mx,x); if(!mx)return D; if(!warm||!big)big=(long)(mx+1)*N;
    if(!warm){std::fill(u.begin(),u.end(),0);std::fill(v.begin(),v.end(),0);}
    int r4c[N],c4r[N]; std::fill(r4c,r4c+N,-1);std::fill(c4r,c4r+N,-1);
    if(warm)for(int i=0;i<N;i++){ long m=INF; for(int j=0;j<N;j++){long c=M[i*N+j]?-M[i*N+j]:big; m=std::min(m,c-v[j]);} u[i]=m; }   // tighten every row
    if(warm==2)for(int i=0;i<N;i++)for(int j=0;j<N;j++)if(M[i*N+j]&&r4c[j]<0&&-M[i*N+j]-u[i]-v[j]==0){r4c[j]=i;c4r[i]=j;break;}  // greedy on tight cells
    for(int cur=0;cur<N;cur++){ if(c4r[cur]>=0)continue; bool act=false; for(int j=0;j<N;j++)act|=M[cur*N+j]>0; if(!act)continue;
      long sp[N],mn=0; int path[N],rem[N],nr=N,sink=-1,i=cur; bool SR[N]={},SC[N]={}; for(int q=0;q<N;q++){rem[q]=N-1-q;sp[q]=INF;path[q]=-1;} long it=0;
      while(sink<0){ it++; int idx=-1; long low=INF; SR[i]=true;
        for(int q=0;q<nr;q++){int j=rem[q]; long r=mn+(M[i*N+j]?-M[i*N+j]:big)-u[i]-v[j]; if(r<sp[j]){sp[j]=r;path[j]=i;} if(sp[j]<low||(sp[j]==low&&r4c[j]<0)){low=sp[j];idx=q;}}
        mn=low; int j=rem[idx]; if(r4c[j]<0)sink=j; else i=r4c[j]; SC[j]=true; rem[idx]=rem[--nr]; }
      u[cur]+=mn; for(int r=0;r<N;r++)if(SR[r]&&r!=cur)u[r]+=mn-sp[c4r[r]]; for(int j=0;j<N;j++)if(SC[j])v[j]-=mn-sp[j];
      int j=sink; for(;;){int r=path[j]; r4c[j]=r; std::swap(c4r[r],j); if(st)st->hops++; if(r==cur)break;}
      if(st){st->iters+=it; st->maxit=std::max(st->maxit,it);} }
    Cfg k; k.w=1<<30; for(int r=0;r<N;r++){k.c[r]=(c4r[r]>=0&&M[r*N+c4r[r]])?c4r[r]:N; if(k.c[r]<N)k.w=std::min(k.w,M[r*N+k.c[r]]);}
    for(int r=0;r<N;r++)if(k.c[r]<N)M[r*N+k.c[r]]-=k.w; D.push_back(k); } }
