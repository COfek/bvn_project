// Runs the circuits on demand matrices and checks every output against ref.h.
//   sim DATA FIRST COUNT DEPTH ENGINES(string of w,s,d,h) MODES(string of u,r,e) OUT.csv
// Setups: unsplit (u), Radix B = 2, 4, 8, 16 (r), Euler depth 1..DEPTH (e). One CSV row per matrix, setup and engine.
#include "Vwwfa.h"
#include "Vwwfa_bin.h"
#include "Vgws.h"
#include "Vgwd.h"
#include "Veuler.h"
#include "Vhung.h"
#include "verilated.h"
#include "ref_hung.h"
#include <cstdio>
#include <cstdlib>
#include <string>
typedef unsigned long long u64;
template<class T> static void tick(T&m){m.clk=0;m.eval();m.clk=1;m.eval();}
template<class T> static void reset(T&m){m.rst=1;m.ld_v=0;tick(m);m.rst=0;}
[[noreturn]] static void die(const char*s){printf("FAILED: %s\n",s);fflush(stdout);exit(1);}
struct Run{u64 clk=0; Dec d;};
static bool same(const Dec&a,const Dec&b){ if(a.size()!=b.size())return false; for(size_t i=0;i<a.size();i++)if(a[i].w!=b[i].w||a[i].c!=b[i].c)return false; return true; }
template<class T> static void load(T&m,const Mat&M,u64&clk){ reset(m); m.ld_v=1; for(int k=0;k<N;k++){for(int r=0;r<N;r++)m.ld_x[r]=M[r*N+(r+k)%N]; tick(m); clk++;} m.ld_v=0; }
template<class T> static Run engine(T&m,const Mat&M){ Run R; load(m,M,R.clk); while(!m.done){ tick(m);R.clk++; if(m.cfg_v){Cfg k;k.w=m.cfg_w;for(int r=0;r<N;r++)k.c[r]=m.cfg_c[r];R.d.push_back(k);} if(R.clk>100000000ull)die("no end");} return R; }
static Run bin(Vwwfa_bin&m,const Mat&M){ Run R; reset(m); m.ld_v=1; for(int k=0;k<N;k++){for(int i=0;i<N/32;i++){uint32_t w=0;for(int q=0;q<32;q++){int r=32*i+q;w|=(uint32_t)(M[r*N+(r+k)%N]&1)<<q;}m.ld_b[i]=w;} tick(m);R.clk++;} m.ld_v=0;
  while(!m.done){tick(m);R.clk++;if(m.cfg_v){Cfg k;k.w=1;for(int r=0;r<N;r++)k.c[r]=m.cfg_c[r];R.d.push_back(k);} if(R.clk>10000000)die("bin: no end");} return R; }
static u64 hash(const Dec&d,u64 h=1469598103934665603ull){ auto a=[&](u64 x){h=(h^x)*1099511628211ull;}; for(auto&k:d){a(k.w);for(short c:k.c)a(c);} return h; }
int main(int argc,char**argv){
  if(argc<8)return 2; FILE*f=fopen(argv[1],"rb"); int first=atoi(argv[2]),cnt=atoi(argv[3]),D=atoi(argv[4]); std::string E=argv[5],Q=argv[6]; FILE*o=fopen(argv[7],"w"); if(!f||!o)return 2;
  auto*W=new Vwwfa;auto*B=new Vwwfa_bin;auto*S=new Vgws;auto*G=new Vgwd;auto*U=new Veuler;auto*H=new Vhung;
  fprintf(o,"matrix,setup,level,engine,N,C,units,split_clocks,engine_clocks,clocks,hash,c_sort,c_greedy,c_repair,c_step,c_wait\n");
  fseek(f,(long)first*N*N*4,SEEK_SET);
  for(int q=0;q<cnt;q++){ Mat M(N*N); if(fread(M.data(),4,N*N,f)!=N*N)die("read");
    auto go=[&](const char*setup,int level,std::vector<std::pair<int,Mat>> parts,u64 split){ for(char e:E){ u64 mx=0,h=1469598103934665603ull,c[5]={}; long K=0,C=0;
        for(auto&[unit,P]:parts){ if(!total(P))continue; Run R; bool b2=setup[0]=='B'&&level==2; Dec ref=e=='w'?ref_wwfa(P):e=='h'?ref_hung(P,0):ref_gw(P,e=='d');
          if(e=='w')R=b2?bin(*B,P):engine(*W,P); else if(e=='s')R=engine(*S,P); else if(e=='h')R=engine(*H,P); else R=engine(*G,P);
          if(!same(R.d,ref)){printf("matrix %d %s%d %c: K %zu, ref %zu\n",first+q,setup,level,e,R.d.size(),ref.size());
            for(size_t i=0;i<std::min(R.d.size(),ref.size());i++)for(int r=0;r<N;r++)if(R.d[i].w!=ref[i].w||R.d[i].c[r]!=ref[i].c[r]){printf("first at matching %zu row %d: w %d col %d, ref w %d col %d\n",i,r,R.d[i].w,R.d[i].c[r],ref[i].w,ref[i].c[r]);i=1<<30;break;}
            die("configurations differ from the software engine");}
          Mat X=P; for(auto&k:R.d){for(int r=0;r<N;r++)if(k.c[r]<N)X[r*N+k.c[r]]-=k.w; K++;C+=(long)k.w*unit;} for(int x:X)if(x)die("not a decomposition");
          if(R.clk>mx){mx=R.clk; if(e=='s'){c[0]=S->c_sort;c[1]=S->c_greedy;c[2]=S->c_repair;c[3]=S->c_step;c[4]=S->c_wait;} if(e=='h'){c[0]=H->n_iter;c[1]=H->c_iter;c[2]=H->c_flip;c[3]=H->c_step;c[4]=H->c_dual;} if(e=='d'){c[0]=G->c_sort;c[1]=G->c_greedy;c[2]=G->c_repair;c[3]=G->c_step;c[4]=G->c_wait;}}
          h=hash(R.d,h); }
        fprintf(o,"%d,%s,%d,%s,%ld,%ld,%zu,%llu,%llu,%llu,%016llx,%llu,%llu,%llu,%llu,%llu\n",first+q+5,setup,level,e=='w'?"wwfa":e=='h'?"maximum":e=='s'?"heavy_static":"heavy",K,C,parts.size(),split,mx,split+mx,h,c[0],c[1],c[2],c[3],c[4]); fflush(o); } };
    if(Q.find('u')!=std::string::npos)go("none",0,{{1,M}},0);
    if(Q.find('r')!=std::string::npos)for(int b:{2,4,8,16}){ std::vector<std::pair<int,Mat>> p; Mat T=M; for(int u=1;total(T);u*=b){Mat P(N*N);for(int e=0;e<N*N;e++){P[e]=T[e]%b;T[e]/=b;} if(total(P))p.push_back({u,P});} go("B",b,p,0); }
    if(Q.find('e')!=std::string::npos){ std::vector<Mat> lv{M}; u64 split=0;
      for(int d=1;d<=D;d++){ std::vector<Mat> nx; u64 mx=0;
        for(Mat&P:lv){ int SS=0;for(int c=0;c<N;c++)SS+=P[c]; u64 clk=0; Mat A=P; std::array<short,N> ex; bool odd=SS&1;
          if(odd){ S->one=1; Run R=engine(*S,A); S->one=0; Dec ref=ref_gw(A,false,true); if(R.d.size()!=1||R.d[0].c!=ref[0].c)die("odd S: matching differs"); clk+=R.clk; ex=ref[0].c; for(int r=0;r<N;r++)A[r*N+ex[r]]--; }
          long st; Mat red=ref_euler(A,st); u64 c0=clk; load(*U,A,clk); Mat got(N*N); int k=0;
          while(!U->done){tick(*U); if(U->out_v){for(int r=0;r<N;r++)got[r*N+(r+k)%N]=U->out_x[r];k++;} else if(!U->done)clk++; if(clk>50000000)die("euler: no end");}
          if(got!=red)die("the split differs from the sequential walk");
          if(getenv("VERB"))printf("matrix %d depth %d: S %d, walk %ld unit steps | clocks %llu (odd %llu): sort %u, walk %u = steps %u + wait %u + laps %u (%u) + stuck %u (%u)\n",first+q+5,d,SS,st,clk,c0,U->c_sort,U->c_walk,U->c_step,U->c_wait,U->c_lap,U->n_lap,U->c_stuck,U->n_stuck);
          mx=std::max(mx,clk); Mat blue(N*N); for(int e=0;e<N*N;e++)blue[e]=A[e]-red[e]; if(odd)for(int r=0;r<N;r++)red[r*N+ex[r]]++; nx.push_back(red);nx.push_back(blue); }
        split+=mx; lv=nx; std::vector<std::pair<int,Mat>> p; for(Mat&P:lv)p.push_back({1,P}); go("euler",d,p,split); } } }
  printf("ok: %d matrices from %d\n",cnt,first); return 0; }
