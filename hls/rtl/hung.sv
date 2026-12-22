// Hungarian: scipy's shortest augmenting paths (Crouse), same tie rules, from scratch for every matching.
// One search iteration handles all N columns at once and takes IT clocks: read the row of values and its dual (1), reduced
// costs and compare with the shortest path so far (2), minimum tree over the open columns, which carries the matched row (3).
// Ties: an open column without a row wins (the last one in scipy's scan order), otherwise the first in that order; the scan
// order is a position register per column. Row duals are updated locally: each scanned row keeps the distance at which it
// was reached. Dual update DU clocks, two clocks per hop when the path is flipped, MT for the minimum tree of the step.
module hung #(parameter N=256, W=14, IT=6, DU=2, MT=3) (
  input logic clk, rst, ld_v, input logic [W-1:0] ld_x [N],   // load: column (row + k) mod N at clock k
  output logic cfg_v, output logic [W-1:0] cfg_w, output logic [8:0] cfg_c [N], output logic done,
  output logic [31:0] c_iter, c_flip, c_dual, c_step, n_iter);
  localparam IW=$clog2(N), INF=32'sh7fffffff;
  typedef logic [IW-1:0] ix; typedef logic [IW:0] ixx;
  logic [W-1:0] val [N][N], mn, x, vmax; logic [N-1:0] adj [N], todo, c4v, r4v, SR, SC;
  int u [N], v [N], sp [N], rch [N], low, base, big, r;       // rch: distance at which a scanned row was reached
  ix path [N], rem [N], r4c [N], c4r [N], i, j, root, pr, t; ixx nr, lc, idx; logic hop, more, fin; logic [3:0] w;
  enum logic [2:0] {LOAD, NEWM, ROW, SEARCH, DUAL, FLIP, STEP, FIN} st;
  always_ff @(posedge clk) begin
    cfg_v=0;
    if (rst) begin st=LOAD; lc=0; done=0; vmax=0; c_iter=0; c_flip=0; c_dual=0; c_step=0; n_iter=0; for (int a=0;a<N;a++) adj[a]='0; end
    else case (st)
      LOAD: if (ld_v) begin
        for (int a=0;a<N;a++) begin : l automatic ix c=ix'(a)+ix'(lc); val[a][c]=ld_x[a]; if (ld_x[a]!=0) adj[a][c]=1; if (ld_x[a]>vmax) vmax=ld_x[a]; end
        lc=lc+1; if (lc==N) begin st=NEWM; big=(int'(vmax)+1)*N; end end
      NEWM: begin c_step=c_step+1; c4v='0; r4v='0; for (int a=0;a<N;a++) begin u[a]=0; v[a]=0; todo[a]=adj[a]!=0; end
        st=todo!=0?ROW:FIN; end
      ROW: begin c_dual=c_dual+1;                                // next row, clear the search
        if (todo==0) begin st=STEP; w=4'(MT+2); end
        else begin more=0; for (int a=N-1;a>=0;a--) if (todo[a]) root=ix'(a); todo[root]=0; i=root; SR='0; SC='0; low=0; nr=N;
          for (int c=0;c<N;c++) begin sp[c]=INF; rem[c]=ix'(N-1-c); end st=SEARCH; w=4'(IT); end end
      SEARCH: begin c_iter=c_iter+1; w=w-1; if (w==0) begin
          n_iter=n_iter+1; w=4'(IT); SR[i]=1; rch[i]=low; base=low-u[i]; low=INF; idx=0; fin=0;
          for (int q=0;q<int'(nr);q++) begin j=rem[q]; r=base+(val[i][j]!=0?-int'(val[i][j]):big)-v[j];
            if (r<sp[j]) begin sp[j]=r; path[j]=i; end
            if (sp[j]<low || (sp[j]==low && !r4v[j])) begin low=sp[j]; idx=ixx'(q); end end
          j=rem[ix'(idx)]; nr=nr-1; rem[ix'(idx)]=rem[ix'(nr)]; SC[j]=1;
          if (r4v[j]) i=r4c[j]; else begin st=DUAL; w=4'(DU); end end end
      DUAL: begin c_dual=c_dual+1; w=w-1; if (w==0) begin
          for (int a=0;a<N;a++) if (SR[a]) u[a]+=low-rch[a];
          for (int c=0;c<N;c++) if (SC[c]) v[c]-=low-sp[c];
          st=FLIP; hop=0; end end
      FLIP: begin c_flip=c_flip+1; hop=!hop; if (!hop) begin
          pr=path[j]; r4c[j]=pr; r4v[j]=1; more=c4v[pr]; t=c4r[pr]; c4r[pr]=j; c4v[pr]=1; j=t; if (pr==root) st=ROW; end end
      STEP: begin c_step=c_step+1; w=w-1; if (w==0) begin
          mn='1; for (int a=0;a<N;a++) begin if (c4v[a] && val[a][c4r[a]]==0) c4v[a]=0; if (c4v[a] && val[a][c4r[a]]<mn) mn=val[a][c4r[a]]; end
          for (int a=0;a<N;a++) begin cfg_c[a]=c4v[a]?9'(c4r[a]):9'(N);
            if (c4v[a]) begin x=val[a][c4r[a]]-mn; val[a][c4r[a]]=x; if (x==0) adj[a][c4r[a]]=0; end end
          cfg_w=mn; cfg_v=1; st=NEWM; end end
      FIN: done=1;
      default:;
    endcase
  end
endmodule
