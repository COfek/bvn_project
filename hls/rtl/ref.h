// Software reference: the paper's engines and split, sequential, on int matrices (ports of the Python code).
// Equal values are ordered by (row, col) everywhere: GW Dynamic's own rule; for GW Static and the Euler split's
// initial lists the Python engines leave ties to numba's quicksort.
#pragma once
#include <vector>
#include <array>
#include <algorithm>
#include <cstring>
#include <cstdint>
constexpr int N=256;
#ifndef REPAIR
#define REPAIR 1                                  // 0: the greedy engines without Augment (run_noaug.sh)
#endif
using Mat=std::vector<int>;                       // N*N
struct Cfg{int w; std::array<short,N> c;};        // c[r] = column, N if unmatched
using Dec=std::vector<Cfg>;
inline int total(const Mat&M){int s=0;for(int x:M)s+=x;return s;}

inline Dec ref_wwfa(Mat M){ Dec D; for(int t=0;;t++){ Cfg k; k.c.fill(N); std::array<char,N> cu{}; int m=0,mn=1<<30;
    for(int s=0;s<N&&m<N;s++){int d=(t+s)%N; for(int r=0;r<N;r++){int c=(r+d)%N; int x=M[r*N+c]; if(x&&k.c[r]==N&&!cu[c]){k.c[r]=c;cu[c]=1;m++;mn=std::min(mn,x);}}}
    if(!m)return D; k.w=mn; for(int r=0;r<N;r++)if(k.c[r]<N)M[r*N+k.c[r]]-=mn; D.push_back(k);} }

inline Dec ref_gw(Mat M,bool dyn,bool one=false){ Dec D; std::vector<int> o; for(int e=0;e<N*N;e++)if(M[e])o.push_back(e);
  Mat key=M; auto lt=[&](int a,int b){return key[a]!=key[b]?key[a]>key[b]:a<b;}; std::sort(o.begin(),o.end(),lt);
  for(;;){ o.erase(std::remove_if(o.begin(),o.end(),[&](int e){return !M[e];}),o.end()); if(o.empty())return D;
    int rc[N],cr[N],fr[N],q[N+1]; std::fill(rc,rc+N,-1);std::fill(cr,cr+N,-1);
    for(int e:o){int r=e/N,c=e%N; if(rc[r]<0&&cr[c]<0){rc[r]=c;cr[c]=r;}}
    for(int r=0;r<N;r++)if((REPAIR||one)&&rc[r]<0){ bool v[N]={0}; int h=0,t=0,f=-1; q[t++]=r;
      while(h<t&&f<0){int u=q[h++]; for(int c=0;c<N;c++)if(M[u*N+c]&&!v[c]){v[c]=1;fr[c]=u; if(cr[c]<0){f=c;break;} q[t++]=cr[c];}}
      while(f>=0){int p=fr[f],pc=rc[p]; rc[p]=f;cr[f]=p;f=pc;} }
    Cfg k; k.w=1<<30; for(int r=0;r<N;r++){k.c[r]=rc[r]<0?N:rc[r]; if(rc[r]>=0)k.w=std::min(k.w,M[r*N+rc[r]]);}
    std::vector<int> b; for(int r=0;r<N;r++)if(rc[r]>=0){M[r*N+rc[r]]-=k.w; b.push_back(r*N+rc[r]);}
    D.push_back(k); if(one)return D;
    if(dyn){ std::vector<char> in(N*N,0); for(int e:b)in[e]=1; std::vector<int> a; for(int e:o)if(!in[e])a.push_back(e);
      for(int e:b)key[e]=M[e]; std::sort(b.begin(),b.end(),lt); o.resize(a.size()+b.size()); std::merge(a.begin(),a.end(),b.begin(),b.end(),o.begin(),lt); } } }

// the four-tier walk, one unit edge at a time; returns red
inline Mat ref_euler(const Mat&M,long&steps){ constexpr int V=2*N; Mat cnt=M,red(N*N,0); std::vector<char> dir(N*N,0); static short st[V][4][N]; int top[V][4]={}; std::vector<int> deg(V,0);
  auto pr=[](int v,int u){return v<N?v*N+u-N:u*N+v-N;};
  for(int v=0;v<V;v++){std::vector<std::pair<int,int>> l; for(int k=0;k<N;k++){int u=v<N?N+k:k; if(int x=M[pr(v,u)]){l.push_back({-x,u});deg[v]+=x;}} std::stable_sort(l.begin(),l.end(),[](auto&a,auto&b){return a.first<b.first;}); for(auto&x:l)st[v][1][top[v][1]++]=x.second;}
  std::vector<short> w; steps=0;
  for(int s=0;s<V;s++){ if(!deg[s])continue; w.push_back(s); while(!w.empty()){ int v=w.back(); if(!deg[v]){w.pop_back();continue;} int same=v<N?1:2,u=-1;
      for(int t=0;t<4&&u<0;t++)while(top[v][t]){int y=st[v][t][top[v][t]-1],e=pr(v,y); if(cnt[e]>0&&(t==0?dir[e]==same:t==1?dir[e]==0:true)){u=y;break;} top[v][t]--;}
      int e=pr(v,u); if(!dir[e]){dir[e]=same;st[v][0][top[v][0]++]=u;st[u][3][top[u][3]++]=v;} else if(dir[e]==3-same){dir[e]=3;st[v][2][top[v][2]++]=u;st[u][2][top[u][2]++]=v;}
      if(v<N)red[e]++; cnt[e]--;deg[v]--;deg[u]--;w.push_back(u);steps++; } }
  return red; }
