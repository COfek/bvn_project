/* measure DATA COUNT DEPTH: plain walk against laps, all components of every level. Odd S: a perfect matching is dropped first. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define N 256
void split_plain(const int*,int*,long*); void split_path(const int*,int*,long*);
static int mt[N], seen[N]; static const int *A;
static int aug(int r){for(int c=0;c<N;c++)if(A[r*N+c]&&!seen[c]){seen[c]=1;if(mt[c]<0||aug(mt[c])){mt[c]=r;return 1;}}return 0;}
int main(int c,char**v){ FILE*f=fopen(v[1],"rb"); int cnt=atoi(v[2]),D=atoi(v[3]); static int lv[2][16][N*N]; static int a[N*N],b[N*N];
  double sum[8][9]={{0}};
  for(int q=0;q<cnt;q++){ if(fread(lv[0][0],4,N*N,f)!=N*N)return 1; int w=0;
    for(int d=1;d<=D;d++){ long mx[9]={0};
      for(int l=0;l<1<<(d-1);l++){ int*M=lv[w][l],S=0,*R=lv[!w][2*l],*B=lv[!w][2*l+1]; for(int j=0;j<N;j++)S+=M[j]; int odd=S&1;
        if(odd){A=M;memset(mt,-1,sizeof mt);for(int r=0;r<N;r++){memset(seen,0,sizeof seen);if(!aug(r))return 3;}for(int j=0;j<N;j++)M[mt[j]*N+j]--;}
        long sa[8]={0},sb[8]={0}; split_plain(M,a,sa); split_path(M,b,sb);
        if(memcmp(a,b,sizeof a)){printf("DIFFERS\n");return 1;}
        for(int e=0;e<N*N;e++){R[e]=a[e];B[e]=M[e]-a[e];} if(odd)for(int j=0;j<N;j++)R[mt[j]*N+j]++;
        if(sa[0]>mx[0])mx[0]=sa[0]; for(int k=0;k<8;k++)if(sb[k]>mx[k+1])mx[k+1]=sb[k]; }
      for(int k=0;k<9;k++)sum[d][k]+=mx[k]; w=!w; } }
  printf("mean over %d matrices of the largest component; all splits identical\ndepth plain | steps stale pops batches batch_vertices laps locked_steps behind\n",cnt);
  for(int d=1;d<=D;d++){printf("%d",d);for(int k=0;k<9;k++)printf(" %.0f",sum[d][k]/cnt);puts("");} }
