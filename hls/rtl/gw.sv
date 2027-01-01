// GW Static (DYN=0) and GW Dynamic (DYN=1), same matchings as the sequential greedy sweep plus BFS repair.
// Greedy: every row walks its own sorted list and proposes; every column keeps the proposal that comes first in the
// global order (value descending, row, column). The order is strict, so the stable outcome is unique: the greedy matching.
// Repair: one BFS row per clock with bit masks, two clocks per hop when the path is flipped. Columns reached by a search
// that failed lead to no free column, so the later searches of the same matching skip them.
// REP=0 leaves the repair out (the matching of an odd Euler split, one=1, keeps it).
// Timing: ARB clocks per arbitration, RST clocks to restart a bumped row's list read, MT clocks for the minimum tree.
module gw #(parameter N=256, W=14, DYN=0, REP=1, ARB=3, RST=2, MT=3) (
  input logic clk, rst, ld_v, one, input logic [W-1:0] ld_x [N],   // load: column (row + k) mod N at clock k
  output logic cfg_v, output logic [W-1:0] cfg_w, output logic [8:0] cfg_c [N], output logic done,
  output logic [31:0] c_sort, c_greedy, c_repair, c_step, c_wait);
  localparam IW=$clog2(N);
  typedef logic [IW-1:0] ix; typedef logic [IW:0] ixx;
  typedef struct packed {logic [W-1:0] v; ix c;} ent;
  logic [W-1:0] val [N][N];           // current value, bank per row, addressed by column
  logic [N-1:0] adj [N], live [N];    // non-zero columns of a row; occupied slots of a row's list
  ent L [2][N][N]; ix posm [N][N]; logic cur;
  // sort
  ixx len [N], p [N], p0 [N], p1 [N], ones [N], onx [N], maxlen, lc; logic [W-1:0] vmax, vmin; logic [3:0] b, bits;
  logic [N-1:0] mk [N]; logic more;
  // greedy
  enum logic [1:0] {SCAN, PROP, HELD, EXH} rs [N];
  ix ptr [N]; logic [2:0] rw [N];     // rw: clocks until the row's list read is ready
  logic cv [N]; ix cr [N]; logic [W-1:0] ck [N];      // column: held?, by which row, with which value
  logic [ARB-1:0] pv [N]; ent e; logic busy;
  // repair
  logic [N-1:0] fr, V, hopeless, colfree, blk [N], m; ixx bh, bt, bq; logic pushed; ix from [N]; logic r2v [N]; ix r2c [N];
  logic sv; ix scur, root, fc, pr; logic hop, flipping, found; ixx pc; logic [N-1:0] changed;
  // update pass of GW Dynamic's lists
  logic pa [N], ps [N]; ix pp [N], hole [N]; ent ins [N]; logic pend [N]; logic anyp;
  logic [3:0] w; logic [W-1:0] mn, x;
  enum logic [3:0] {LOAD, EXTR, SORT, GINIT, GREEDY, RNEXT, RBFS, RFLIP, STEP, FIN} st;

  function automatic ixx nxt(input logic [N-1:0] a, input ixx from_);  // first set bit at or after from_, N if none
    logic [N-1:0] y; y = from_[IW] ? '0 : (a >> from_);
    nxt = N; if (y!=0) begin : f for (int i=0;i<N;i+=32) if (y[i+:32]!=0) begin
      for (int j=0;j<32;j++) if (y[i+j]) begin nxt = from_+ixx'(i+j); return nxt; end end end
  endfunction
  // may row r read slot q of its list? (not past the update pass)
  function automatic logic safe(input int r, input ix q); safe = !pa[r] || q < (ps[r] ? hole[r] : pp[r]); endfunction

  always_ff @(posedge clk) begin
    cfg_v=0;
    if (rst) begin st=LOAD; lc=0; done=0; vmax=0; vmin='1; cur=0; c_sort=0; c_greedy=0; c_repair=0; c_step=0; c_wait=0;
      for (int r=0;r<N;r++) begin len[r]=0; pa[r]=0; adj[r]='0; end end
    else begin
      // ---- GW Dynamic: each row's list update, one slot per clock, ahead of the next sweep ----
      anyp=0;
      if (DYN!=0) for (int r=0;r<N;r++) if (pa[r]) begin : pass automatic ixx q; automatic ent z;
        anyp=1; z=L[cur][r][pp[r]]; q=nxt(live[r], ixx'(pp[r])+1);
        if (!ps[r]) begin                                   // looking for the matched entry
          if (z.c==ins[r].c) begin
            if (ins[r].v==0) begin live[r][pp[r]]=0; pa[r]=0; end
            else begin hole[r]=pp[r]; ps[r]=1; if (q==N) begin L[cur][r][hole[r]]=ins[r]; pa[r]=0; end else pp[r]=ix'(q); end end
          else pp[r]=ix'(q); end
        else if (z.v<ins[r].v || (z.v==ins[r].v && z.c>ins[r].c)) begin L[cur][r][hole[r]]=ins[r]; pa[r]=0; end
        else begin L[cur][r][hole[r]]=z; hole[r]=pp[r];
          if (q==N) begin L[cur][r][hole[r]]=ins[r]; pa[r]=0; end else pp[r]=ix'(q); end end
      case (st)
      LOAD: if (ld_v) begin
        for (int r=0;r<N;r++) begin : l automatic ix c=ix'(r)+ix'(lc);
          val[r][c]=ld_x[r]; if (ld_x[r]!=0) begin adj[r][c]=1; len[r]=len[r]+1;
            if (ld_x[r]>vmax) vmax=ld_x[r]; if (ld_x[r]<vmin) vmin=ld_x[r]; end end
        lc=lc+1; if (lc==N) begin st=EXTR; maxlen=0; bits=0;
          for (int i=0;i<W;i++) if (vmax[i]) bits=4'(i+1); if (vmin==vmax) bits=0;
          for (int r=0;r<N;r++) begin mk[r]=adj[r]; p[r]=0; ones[r]=0; live[r]='0; if (len[r]>maxlen) maxlen=len[r]; end end end
      EXTR: begin c_sort=c_sort+1; more=0;                  // non-zero cells to a list, one per row and clock
        for (int r=0;r<N;r++) if (p[r]<len[r]) begin : ex automatic ix c=ix'(nxt(mk[r],0));
          e.c=c; e.v=val[r][c]; L[0][r][ix'(p[r])]=e; posm[r][c]=ix'(p[r]); mk[r][c]=0; live[r][ix'(p[r])]=1;
          if (e.v[0]) ones[r]=ones[r]+1; p[r]=p[r]+1; if (p[r]<len[r]) more=1; end
        if (!more) begin b=0; st=bits==0?GINIT:SORT; for (int r=0;r<N;r++) begin p[r]=0; p1[r]=0; p0[r]=ones[r]; onx[r]=0; end end end
      SORT: begin c_sort=c_sort+1; more=0;                  // stable split by bit b, ones first
        for (int r=0;r<N;r++) if (p[r]<len[r]) begin : so automatic ix q;
          e=L[cur][r][ix'(p[r])]; if (e.v[b]) begin q=ix'(p1[r]); p1[r]=p1[r]+1; end else begin q=ix'(p0[r]); p0[r]=p0[r]+1; end
          L[!cur][r][q]=e; posm[r][e.c]=q; if (b+1<W && e.v[b+1]) onx[r]=onx[r]+1; p[r]=p[r]+1; if (p[r]<len[r]) more=1; end
        if (!more) begin cur=!cur; b=b+1; if (b==bits) st=GINIT;
          for (int r=0;r<N;r++) begin p[r]=0; p1[r]=0; p0[r]=onx[r]; onx[r]=0; end end end
      GINIT: begin c_greedy=c_greedy+1; more=0;
        for (int r=0;r<N;r++) begin : gi automatic ixx q=nxt(live[r],0);
          cv[r]=0; pv[r]='0; changed[r]=0; rw[r]=3'(RST-1);
          if (adj[r]!=0) begin more=1; rs[r]=SCAN; ptr[r]=ix'(q); end else rs[r]=EXH; end
        st=more?GREEDY:FIN; end
      GREEDY: begin c_greedy=c_greedy+1; busy=0;
        // columns decide on the proposals that entered ARB clocks ago
        for (int r=0;r<N;r++) if (pv[r][ARB-1]) begin : ar automatic ix c; automatic int o; automatic ixx q; automatic logic lose;
          e=L[cur][r][ptr[r]]; c=e.c; o=int'(cr[c]); lose=cv[c] && (ck[c]>e.v || (ck[c]==e.v && cr[c]<ix'(r)));
          if (!lose) begin if (cv[c]) begin q=nxt(live[o],ixx'(ptr[o])+1); if (q==N) rs[o]=EXH; else begin rs[o]=SCAN; ptr[o]=ix'(q); rw[o]=3'(RST); end end
            cv[c]=1; cr[c]=ix'(r); ck[c]=e.v; rs[r]=HELD; end
          else begin q=nxt(live[r],ixx'(ptr[r])+1); if (q==N) rs[r]=EXH; else begin rs[r]=SCAN; ptr[r]=ix'(q); rw[r]=1; end end end
        // rows: examine one list entry per clock against the column's holder; propose if it would win
        for (int r=0;r<N;r++) begin pv[r]=pv[r]<<1;
          if (rs[r]==SCAN) begin busy=1;
            if (rw[r]!=0) rw[r]=rw[r]-1;
            else if (safe(r,ptr[r])) begin : sc automatic ixx q; e=L[cur][r][ptr[r]];
              if (!live[r][ptr[r]]) begin                    // the update pass has just emptied this slot
                q=nxt(live[r],ixx'(ptr[r])); if (q==N) rs[r]=EXH; else ptr[r]=ix'(q); end
              else if (cv[e.c] && (ck[e.c]>e.v || (ck[e.c]==e.v && cr[e.c]<ix'(r)))) begin
                q=nxt(live[r],ixx'(ptr[r])+1); if (q==N) rs[r]=EXH; else ptr[r]=ix'(q); end
              else begin rs[r]=PROP; pv[r][0]=1; end end end
          else if (rs[r]==PROP) busy=1; end
        if (!busy) begin
          for (int r=0;r<N;r++) begin fr[r]=rs[r]!=HELD; r2v[r]=rs[r]==HELD; r2c[r]=L[cur][r][ptr[r]].c; colfree[r]=!cv[r]; end
          for (int r=0;r<N;r++) if (adj[r]==0) fr[r]=0;     // a drained row has nothing to repair
          hopeless='0; w=4'(MT+2); st=(REP!=0 || one) && fr!=0?RNEXT:STEP; end end
      RNEXT: begin c_repair=c_repair+1;
        if (fr==0) begin w=4'(MT+2); st=STEP; end
        else begin root=ix'(nxt(fr,0)); fr[root]=0; scur=root; sv=1; V=hopeless; bh=0; bt=0; st=RBFS; end end
      RBFS: begin c_repair=c_repair+1; found=0; bq=bt; pushed=0;   // a block pushed now can be read from the next clock
        if (sv) begin m=adj[scur]&~V; sv=0;
          if ((m&colfree)!=0) begin found=1; fc=ix'(nxt(m&colfree,0)); from[fc]=scur; m&=(N'(1)<<fc)-1; end
          for (int c=0;c<N;c++) if (m[c]) from[c]=scur; V|=m;
          if (m!=0) begin blk[ix'(bt)]=m; bt=bt+1; pushed=1; end end
        if (found) begin st=RFLIP; hop=0; end
        else if (bh!=bq) begin : dq automatic ix c=ix'(nxt(blk[ix'(bh)],0));
          scur=cr[c]; sv=1; blk[ix'(bh)][c]=0; if (blk[ix'(bh)]==0) bh=bh+1; end
        else if (!pushed) begin hopeless=V; st=RNEXT; end end
      RFLIP: begin c_repair=c_repair+1; hop=!hop; if (!hop) begin
          pr=from[fc]; pc=r2v[pr]?ixx'(r2c[pr]):ixx'(N); r2v[pr]=1; r2c[pr]=fc; cr[fc]=pr; colfree[fc]=0; changed[pr]=1;
          if (pc==N) st=RNEXT; else fc=ix'(pc); end end
      STEP: if (anyp) c_wait=c_wait+1; else begin c_step=c_step+1; w=w-1; if (w==0) begin
          mn='1; for (int r=0;r<N;r++) if (r2v[r] && val[r][r2c[r]]<mn) mn=val[r][r2c[r]];
          for (int r=0;r<N;r++) begin cfg_c[r]=r2v[r]?9'(r2c[r]):9'(N);
            if (r2v[r]) begin x=val[r][r2c[r]]-mn; val[r][r2c[r]]=x; if (x==0) adj[r][r2c[r]]=0;
              if (DYN==0) begin if (x==0) live[r][posm[r][r2c[r]]]=0; end
              else begin pa[r]=1; ps[r]=0; ins[r].v=x; ins[r].c=r2c[r]; pp[r]=changed[r]?ix'(nxt(live[r],0)):ptr[r]; end end end
          cfg_w=mn; cfg_v=1; st=one?FIN:GINIT; end end
      FIN: done=1;
      default:;
      endcase
    end
  end
endmodule
