// Euler split, four tiers ("heuristic_ruined"): the same red and blue as the sequential walk.
//  * one step of the walk per clock, as long as the next vertex's choice is ready, and a second one (SPC = 2) after an
//    easy step: a pair already locked this way with more than one copy left, which changes counters only;
//  * a closed lap whose choices would all repeat is taken as many times as it can be in one batch (LAP clocks):
//    masked minimum over the lap's 2N out-edge counters, then a parallel subtract. The path (on) holds the
//    vertices whose choices lead here; bar is the last position whose choice has changed since;
//  * every vertex drops its own used-up stack entries in the background, one per stack and clock;
//    a changed choice is ready REF clocks after its stacks have settled;
//  * no walk stack: when the walk is stuck, a maximum tree finds the last visited vertex with demand left (STK clocks).
// Vertices: rows 0..N-1, columns N..2N-1.
module euler #(parameter N=256, W=14, REF=2, LAP=6, STK=5, SPC=2) (
  input logic clk, rst, ld_v, input logic [W-1:0] ld_x [N],   // load: column (row + k) mod N at clock k
  output logic out_v, output logic [W-1:0] out_x [N],          // red, same order, after the split
  output logic done, output logic [31:0] c_sort, c_walk, c_step, c_wait, c_lap, c_stuck, n_lap, n_stuck);
  localparam IW=$clog2(N), V=2*N;
  typedef logic [IW-1:0] ix; typedef logic [IW:0] vx; typedef logic [21:0] tm;
  typedef struct packed {logic [W-1:0] v; ix c;} ent;
  logic [W-1:0] cnt [N][N], red [N][N]; logic [1:0] dir [N][N];   // per pair; bank per row, a copy per column
  ent L [2][V][N]; logic cur;                                       // sorted lists; L[cur] is then the empty tier
  ix sk [V][4][N]; vx top [V][4];                                   // stacks 0 consistent, 1 empty, 2 non-consistent, 3 opposite
  vx len [V], p [V], p0 [V], p1 [V], ones [V], onx [V], maxlen, lc; logic [W-1:0] vmax, vmin; logic [3:0] b, bits;
  logic [N-1:0] mk [V]; logic more; ent e;
  logic [17:0] deg [V]; tm pos [V], now, bar; logic on [V], vis [V]; vx out [V];  logic go, easy;
  logic act [V], set [V], nxv [V]; ix nx [V]; tm ready [V], ck;
  vx v, u, s0, z; ix i, j; logic fresh, side, found, push; logic [1:0] d; logic [3:0] w; logic [W-1:0] mn; tm best;
  enum logic [3:0] {LOAD, EXTR, SORT, START, WALK, LAPS, STUCK, OUT, FIN} st;
  function automatic ix ffs(input logic [N-1:0] a);
    ffs=0; for (int k=0;k<N;k+=32) if (a[k+:32]!=0) begin for (int q=0;q<32;q++) if (a[k+q]) begin ffs=ix'(k+q); return ffs; end end
  endfunction
  // row and column of the pair (vertex x, neighbour y on the other side)
  function automatic ix R(input vx x, input ix y); R=x[IW]?y:ix'(x); endfunction
  function automatic ix C(input vx x, input ix y); C=x[IW]?ix'(x):y; endfunction
  function automatic logic dead(input vx x, input int t, input ix y); logic [1:0] dd; dd=dir[R(x,y)][C(x,y)];
    dead = cnt[R(x,y)][C(x,y)]==0 || (t==0 && dd!=(x[IW]?2'd2:2'd1)) || (t==1 && dd!=0); endfunction

  always_ff @(posedge clk) begin
    out_v=0;
    if (rst) begin st=LOAD; lc=0; done=0; vmax=0; vmin='1; cur=0; ck=0;
      c_sort=0; c_walk=0; c_step=0; c_wait=0; c_lap=0; c_stuck=0; n_lap=0; n_stuck=0;
      for (int x=0;x<V;x++) begin len[x]=0; mk[x]='0; deg[x]=0; end end
    else begin
      ck=ck+1;
      case (st)
      LOAD: if (ld_v) begin
        for (int r=0;r<N;r++) begin : l automatic ix c=ix'(r)+ix'(lc);
          cnt[r][c]=ld_x[r]; red[r][c]=0; dir[r][c]=0;
          if (ld_x[r]!=0) begin mk[r][c]=1; mk[N+int'(c)][r]=1; len[r]=len[r]+1; len[N+int'(c)]=len[N+int'(c)]+1;
            deg[r]+=18'(ld_x[r]); deg[N+int'(c)]+=18'(ld_x[r]);
            if (ld_x[r]>vmax) vmax=ld_x[r]; if (ld_x[r]<vmin) vmin=ld_x[r]; end end
        lc=lc+1; if (lc==N) begin st=EXTR; maxlen=0; bits=0;
          for (int q=0;q<W;q++) if (vmax[q]) bits=4'(q+1); if (vmin==vmax) bits=0;
          for (int x=0;x<V;x++) begin p[x]=0; ones[x]=0; end end end
      EXTR: begin c_sort=c_sort+1; more=0;
        for (int x=0;x<V;x++) if (p[x]<len[x]) begin e.c=ffs(mk[x]); e.v=cnt[R(vx'(x),e.c)][C(vx'(x),e.c)];
          L[0][x][ix'(p[x])]=e; mk[x][e.c]=0; if (e.v[0]) ones[x]=ones[x]+1; p[x]=p[x]+1; if (p[x]<len[x]) more=1; end
        if (!more) begin b=0; st=bits==0?START:SORT; for (int x=0;x<V;x++) begin p[x]=0; p1[x]=0; p0[x]=ones[x]; onx[x]=0; end end end
      SORT: begin c_sort=c_sort+1; more=0;
        for (int x=0;x<V;x++) if (p[x]<len[x]) begin : so automatic ix q; e=L[cur][x][ix'(p[x])];
          if (e.v[b]) begin q=ix'(p1[x]); p1[x]=p1[x]+1; end else begin q=ix'(p0[x]); p0[x]=p0[x]+1; end
          L[!cur][x][q]=e; if (b+1<W && e.v[b+1]) onx[x]=onx[x]+1; p[x]=p[x]+1; if (p[x]<len[x]) more=1; end
        if (!more) begin cur=!cur; b=b+1; if (b==bits) st=START;
          for (int x=0;x<V;x++) begin p[x]=0; p1[x]=0; p0[x]=onx[x]; onx[x]=0; end end end
      START: begin c_walk=c_walk+1; now=0; bar=0; fresh=1; st=WALK; v=0; found=0;   // first vertex with demand
        for (int x=V-1;x>=0;x--) if (deg[x]!=0) begin v=vx'(x); found=1; end
        for (int x=0;x<V;x++) begin on[x]=0; vis[x]=0; pos[x]=0; if (c_walk==1) begin
          for (int t=0;t<4;t++) top[x][t]=0; top[x][1]=len[x]; nxv[x]=0; act[x]=1; set[x]=0; ready[x]=ck; end end
        if (!found) begin st=OUT; lc=0; end end
      WALK: begin c_walk=c_walk+1; go=1;
        for (int h=0;h<SPC;h++) if (go) begin
          go=0;
          if (fresh && on[v] && pos[v]>bar) begin               // a lap closed at v
            if (h==0) begin st=LAPS; w=4'(LAP-1); c_lap=c_lap+1; end end
          else begin
            if (fresh) begin now=now+1; pos[v]=now; on[v]=1; vis[v]=1; fresh=0; end
            if (deg[v]==0) begin if (h==0) begin st=STUCK; w=4'(STK); end end
            else if (!(set[v] && ck>=ready[v])) begin if (h==0) c_wait=c_wait+1; end
            else begin c_step=c_step+1; side=v[IW];
              u={~side,nx[v]}; i=R(v,nx[v]); j=C(v,nx[v]); out[v]=u; d=dir[i][j]; push=0;
              easy=(d==(side?2'd2:2'd1) || d==3) && cnt[i][j]>1; go=easy;
              if (d==0) begin dir[i][j]=side?2'd2:2'd1; sk[v][0][ix'(top[v][0])]=nx[v]; top[v][0]=top[v][0]+1;
                sk[u][3][ix'(top[u][3])]=ix'(v); top[u][3]=top[u][3]+1; end
              else if (d==(side?2'd1:2'd2)) begin dir[i][j]=3; push=1; sk[v][2][ix'(top[v][2])]=nx[v]; top[v][2]=top[v][2]+1;
                sk[u][2][ix'(top[u][2])]=ix'(v); top[u][2]=top[u][2]+1; end
              if (push && on[u] && pos[u]>bar) bar=pos[u];
              if (!side) red[i][j]+=1; cnt[i][j]-=1; deg[v]-=1; deg[u]-=1;
              if (cnt[i][j]==0 && pos[v]>bar) bar=pos[v];
              if (!easy) begin act[v]=1; act[u]=1; end
              v=u; fresh=1; end end end end
      LAPS: begin c_walk=c_walk+1; c_lap=c_lap+1; w=w-1; if (w==0) begin
          mn='1; for (int x=0;x<V;x++) if (on[x] && pos[x]>=pos[v]) begin : lm automatic ix y=ix'(out[x]);
            if (cnt[R(vx'(x),y)][C(vx'(x),y)]<mn) mn=cnt[R(vx'(x),y)][C(vx'(x),y)]; end
          if (out[out[v]]==v) begin if (R(v,ix'(out[v]))==R(out[v],ix'(v))) mn=mn>>1; end   // a lap over one pair and back
          n_lap=n_lap+1;
          if (mn==0) bar=pos[v]; else for (int x=0;x<V;x++) if (on[x] && pos[x]>=pos[v]) begin : ls automatic ix y=ix'(out[x]);
            i=R(vx'(x),y); j=C(vx'(x),y); cnt[i][j]-=mn; if (x<N) red[i][j]+=mn; deg[x]-=18'(mn)<<1; act[x]=1; act[out[x]]=1;
            if (vx'(x)!=v) on[x]=0; end
          on[v]=0; st=WALK; end end
      STUCK: begin c_walk=c_walk+1; c_stuck=c_stuck+1; w=w-1; if (w==0) begin
          n_stuck=n_stuck+1; best=0; found=0;
          for (int x=0;x<V;x++) if (vis[x]) begin if (deg[x]==0) begin on[x]=0; vis[x]=0; end else if (pos[x]>=best) begin best=pos[x]; v=vx'(x); found=1; end end
          if (found) begin bar=now; on[v]=0; fresh=1; st=WALK; end else st=START; end end
      OUT: begin out_v=1; for (int r=0;r<N;r++) out_x[r]=red[r][ix'(r)+ix'(lc)]; lc=lc+1; if (lc==N) st=FIN; end
      FIN: done=1;
      default:;
      endcase
      // ---- every vertex: drop one used-up entry per stack, then settle its choice ----
      if (st==WALK || st==LAPS || st==STUCK) for (int x=0;x<V;x++) if (act[x]) begin : cl
        automatic logic popped=0, have=0; automatic ix y, c=0;
        for (int t=0;t<4;t++) if (top[x][t]!=0) begin y=ix'(top[x][t]-1); y=(t==1)?L[cur][x][y].c:sk[x][t][y];
          if (dead(vx'(x),t,y)) begin top[x][t]=top[x][t]-1; popped=1; end
          else if (!have && !popped) begin have=1; c=y; end end
        set[x]=have;
        if (have) begin if (!nxv[x] || nx[x]!=c) begin nxv[x]=1; nx[x]=c; ready[x]=ck+tm'(REF); end end
        else nxv[x]=0;
        if (!popped) act[x]=0; end
    end
  end
endmodule
