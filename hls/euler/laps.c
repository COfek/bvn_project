/* Euler split, four tiers ("heuristic_ruined"), plain and with whole laps taken at once.
 * Both must return the same red matrix. Ties in the initial order: stable (row-major). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define N 256
#define V (2*N)
enum {CONS, EMPTY, NCONS, OPP};
static int cnt[N][N], dir[N][N];
static int16_t stk[V][4][N]; static int top[V][4], deg[V];
static int pr(int v,int u){return v<N ? v*N+u-N : u*N+v-N;}

static void init(const int *M){
    memset(top,0,sizeof top); memset(deg,0,sizeof deg); memset(dir,0,sizeof dir);
    memcpy(cnt,M,sizeof cnt);
    for(int v=0;v<V;v++){ int m=0;
        for(int k=0;k<N;k++){ int u=v<N?N+k:k, x=cnt[0][pr(v,u)]; if(!x)continue; deg[v]+=x;
            int q=m++; while(q>0 && cnt[0][pr(v,stk[v][EMPTY][q-1])]<x){stk[v][EMPTY][q]=stk[v][EMPTY][q-1];q--;}
            stk[v][EMPTY][q]=u; }
        top[v][EMPTY]=m; }
}
static long stale;
static int choose(int v){
    int same=v<N?1:2;
    for(int t=0;t<4;t++) while(top[v][t]){
        int u=stk[v][t][top[v][t]-1], e=pr(v,u), c=cnt[0][e], d=dir[0][e];
        if(c>0 && (t==CONS? d==same : t==EMPTY? d==0 : 1)) return u;
        top[v][t]--; stale++; }
    return -1;
}
/* returns 1 if a non-consistent pair was pushed at u (u's choice may change) */
static int lock(int v,int u){
    int e=pr(v,u), same=v<N?1:2; int *d=&dir[0][e];
    if(*d==0){*d=same; stk[v][CONS][top[v][CONS]++]=u; stk[u][OPP][top[u][OPP]++]=v;}
    else if(*d==3-same){*d=3; stk[v][NCONS][top[v][NCONS]++]=u; stk[u][NCONS][top[u][NCONS]++]=v; return 1;}
    return 0;
}
/* st: steps, stale pops, walk pops */
void split_plain(const int *M,int *red,long *st){
    init(M); stale=0; long edges=0,steps=0,pops=0; for(int i=0;i<N;i++)edges+=deg[i];
    memset(red,0,sizeof cnt); int16_t *w=malloc(2*(edges+2));
    for(int s=0;s<V;s++){ if(!deg[s])continue; long tp=0; w[tp++]=s;
        while(tp){ int v=w[tp-1]; if(!deg[v]){tp--;pops++;continue;}
            int u=choose(v), e=pr(v,u); lock(v,u); if(v<N)red[e]++;
            cnt[0][e]--;deg[v]--;deg[u]--;w[tp++]=u;steps++; } }
    free(w); st[0]=steps;st[1]=stale;st[2]=pops;
}
/* st: steps, stale pops, list pops, laps batches, vertices in batched laps, laps taken in batches */
void split_laps(const int *M,int *red,long *st){
    init(M); stale=0; memset(red,0,sizeof cnt); memset(st,0,6*sizeof(long));
    static int prev[V+1], next[V+1], out[V]; static long pos[V];
    long now=0, barrier=-1; const int H=V;          /* list of vertices by last visit, H = head */
    for(int v=0;v<V;v++)pos[v]=-1;
    for(int s=0;s<V;s++){ if(!deg[s])continue;
        prev[H]=next[H]=H; for(int v=0;v<V;v++){pos[v]=-1;} barrier=now;
        int v=s, fresh=1;                             /* fresh: v just reached by a step (or the start) */
        for(;;){
            if(fresh){
                if(pos[v]>=0){                       /* v is on the list: a lap closed */
                    if(pos[v]>barrier){
                        int t=1<<30, L=0;
                        for(int x=v;;){ int c=cnt[0][pr(x,out[x])]; if(c<t)t=c; L++; x=next[x]; if(x==H)break; }
                        if(L==2 && pr(v,out[v])==pr(out[v],out[out[v]])) t/=2;
                        if(t){ for(int x=v;x!=H;x=next[x]){ int e=pr(x,out[x]); cnt[0][e]-=t; if(x<N)red[e]+=t; deg[x]-=2*t; }
                            st[3]++; st[4]+=L; st[5]+=t; }
                    }
                    if(pos[v]>barrier)barrier=pos[v];
                    next[prev[v]]=next[v]; prev[next[v]]=prev[v];
                }
                next[prev[H]]=v; prev[v]=prev[H]; next[v]=H; prev[H]=v; pos[v]=++now;
            }
            if(!deg[v]){ prev[H]=prev[v]; next[prev[v]]=H; pos[v]=-1; st[2]++; barrier=now; if(prev[H]==H)break; v=prev[H]; fresh=0; continue; }
            int u=choose(v), e=pr(v,u); out[v]=u;
            if(!fresh){ pos[v]=++now; barrier=now-1; }
            if(lock(v,u) && pos[u]>barrier) barrier=pos[u];
            if(v<N)red[e]++; cnt[0][e]--;deg[v]--;deg[u]--; st[0]++;
            if(!cnt[0][e] && pos[v]>barrier) barrier=pos[v];
            v=u; fresh=1;
        } }
    st[1]=stale;
}
/* As split_laps, but the path is kept simple: after a batch the lap's vertices leave the path (they stay "visited" for the
 * stuck rule), so a lap through older vertices is seen at the first return.
 * st: steps, stale pops, stuck, batches, vertices in batched laps, laps in batches, steps on a pair already locked this way,
 *     arrivals at a path vertex behind the barrier */
void split_path(const int *M,int *red,long *st){
    init(M); stale=0; memset(red,0,sizeof cnt); memset(st,0,8*sizeof(long));
    static int out[V],on[V],vis[V]; static long pos[V]; long now=0,bar=0;
    memset(on,0,sizeof on);memset(vis,0,sizeof vis);
    for(int s=0;s<V;s++){ if(!deg[s])continue; int v=s; memset(on,0,sizeof on);memset(vis,0,sizeof vis);
        for(;;){
            if(on[v]){ if(pos[v]>bar){ int t=1<<30,L=0; for(int x=0;x<V;x++)if(on[x]&&pos[x]>=pos[v]){int c=cnt[0][pr(x,out[x])];if(c<t)t=c;L++;}
                    if(L==2)t/=2;
                    if(t){st[3]++;st[4]+=L;st[5]+=t; long p=pos[v]; for(int x=0;x<V;x++)if(on[x]&&pos[x]>=p){int e=pr(x,out[x]);cnt[0][e]-=t;if(x<N)red[e]+=t;deg[x]-=2*t;on[x]=0;}}
                    else on[v]=0,bar=pos[v]; }
                else st[7]++; }
            pos[v]=++now; on[v]=vis[v]=1;
            if(!deg[v]){ st[2]++; long b=-1; v=-1; for(int x=0;x<V;x++)if(vis[x]){if(!deg[x])vis[x]=on[x]=0; else if(pos[x]>b){b=pos[x];v=x;}} if(v<0)break; bar=now; on[v]=0; continue; }
            int u=choose(v),e=pr(v,u); out[v]=u; if(dir[0][e]==(v<N?1:2)||dir[0][e]==3)st[6]++;
            if(lock(v,u)&&pos[u]>bar&&on[u])bar=pos[u];
            if(v<N)red[e]++; cnt[0][e]--;deg[v]--;deg[u]--;st[0]++;
            if(!cnt[0][e]&&pos[v]>bar)bar=pos[v];
            v=u;
        } }
    st[1]=stale;
}
/* Bound: at every arrival follow the current choices; batch if they return here over locked pairs only.
 * st: steps, batches, batch vertices, laps, maximal runs of consecutive locked steps, steps not locked, exhausting steps, - */
void split_oracle(const int *M,int *red,long *st){
    init(M); memset(red,0,sizeof cnt); memset(st,0,8*sizeof(long)); static int vis[V],seen[V],f[V]; static long pos[V]; long now=0; static int stamp=0;
    for(int s=0;s<V;s++){ if(!deg[s])continue; int v=s,run=0; memset(vis,0,sizeof vis);
        for(;;){ pos[v]=++now; vis[v]=1;
            if(!deg[v]){ run=0; long b=-1; v=-1; for(int x=0;x<V;x++)if(vis[x]){if(!deg[x])vis[x]=0; else if(pos[x]>b){b=pos[x];v=x;}} if(v<0)break; continue; }
            stamp++; int x=v,ok=1,t=1<<30,L=0;
            do{ seen[x]=stamp; int u=deg[x]?choose(x):-1; if(u<0){ok=0;break;} int e=pr(x,u),d=dir[0][e]; if(d!=(x<N?1:2)&&d!=3){ok=0;break;} f[x]=u; if(cnt[0][e]<t)t=cnt[0][e]; L++; x=u; }while(seen[x]!=stamp);
            if(ok&&x==v){ if(L==2)t/=2; if(t){ st[1]++;st[2]+=L;st[3]+=t; x=v; do{int e=pr(x,f[x]);cnt[0][e]-=t;if(x<N)red[e]+=t;deg[x]-=2*t;x=f[x];pos[x]=++now;}while(x!=v); run=0; if(!deg[v])continue; } }
            int u=choose(v),e=pr(v,u),d=dir[0][e]; if(d==(v<N?1:2)||d==3){if(!run)st[4]++;run=1;}else{st[5]++;run=0;}
            lock(v,u); if(v<N)red[e]++; cnt[0][e]--;deg[v]--;deg[u]--;st[0]++; if(!cnt[0][e]){st[6]++;run=0;} v=u; } }
}
