// count_hung DATA FIRST COUNT DEPTH: configurations and search iterations of Hungarian, from scratch and warm
#include "ref_hung.h"
#include <cstdio>
#include <cstdlib>
int main(int c,char**a){ FILE*f=fopen(a[1],"rb"); int first=atoi(a[2]),cnt=atoi(a[3]),D=atoi(a[4]); fseek(f,(long)first*N*N*4,SEEK_SET);
  for(int q=0;q<cnt;q++){ Mat M(N*N); if(fread(M.data(),4,N*N,f)!=N*N)return 1; std::vector<Mat> lv{M};
    for(int d=0;d<=D;d++){ if(d){std::vector<Mat> nx; for(Mat&P:lv){Mat A=P;int S=0;for(int j=0;j<N;j++)S+=P[j]; Dec o; if(S&1){o=ref_gw(A,false,true);for(int r=0;r<N;r++)A[r*N+o[0].c[r]]--;} long s;Mat r=ref_euler(A,s),b(N*N);for(int e=0;e<N*N;e++)b[e]=A[e]-r[e];if(S&1)for(int x=0;x<N;x++)r[x*N+o[0].c[x]]++;nx.push_back(r);nx.push_back(b);}lv=nx;}
      for(int w=0;w<3;w++){ long K=0,C=0,mi=0,mh=0,mk=0; unsigned long long h=1469598103934665603ull; for(Mat&P:lv){HStat s;Dec x=ref_hung(P,w,&s);K+=x.size();for(auto&k:x){C+=k.w;h=(h^k.w)*1099511628211ull;for(short z:k.c)h=(h^z)*1099511628211ull;} if(s.iters>mi){mi=s.iters;mh=s.hops;mk=x.size();}}
        printf("%d depth %d %s N %ld C %ld | slowest part: K %ld iterations %ld (%.0f per matching) hops %ld hash %016llx\n",first+q+5,d,w==0?"scratch":w==1?"warm   ":"warm+gr",K,C,mk,mi,(double)mi/mk,mh,h); fflush(stdout);} } } }
