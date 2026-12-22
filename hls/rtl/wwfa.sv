// WWFA, rotating start, weighted entries: one wrapped diagonal per clock.
// Memory: one bank per row, addressed by diagonal d = (col - row) mod N, so a diagonal is one word of every bank.
// Clocks per matching: 1 (first read) + diagonals visited + 1 (values) + MT (minimum tree) + 1 (subtract).
module wwfa #(parameter N=256, W=14, MT=3) (
  input logic clk, rst, ld_v, input logic [W-1:0] ld_x [N],       // load: diagonal 0, 1, ... N-1
  output logic cfg_v, output logic [W-1:0] cfg_w, output logic [8:0] cfg_c [N], // cfg_c = N: row unmatched
  output logic done);
  localparam IW=$clog2(N);
  logic [W-1:0] val [N][N];           // val[row][diagonal]
  logic [N-1:0] nz [N];               // nz[diagonal][row]
  logic [N-1:0] rfree, cfree, take;   // cfree is rotated: bit r is column (r + d) mod N
  logic [IW-1:0] d, t, sel [N];
  logic [IW:0] k; logic [3:0] w; logic [W-1:0] mn; logic any;
  enum logic [2:0] {LOAD, HEAD, SWEEP, TAIL, FIN} st;
  always_ff @(posedge clk) begin
    cfg_v = 0;
    if (rst) begin st=LOAD; k=0; t=0; done=0; end
    else case (st)
      LOAD: if (ld_v) begin
        for (int r=0;r<N;r++) begin val[r][k[IW-1:0]]=ld_x[r]; nz[k[IW-1:0]][r]=|ld_x[r]; end
        k=k+1; if (k==N) st=HEAD; end
      HEAD: begin rfree='1; cfree='1; d=t; k=0; any=0; st=SWEEP; end
      SWEEP: begin
        take=nz[d]&rfree&cfree; rfree&=~take; cfree&=~take; cfree={cfree[0],cfree[N-1:1]};
        if (|take) begin any=1; for (int r=0;r<N;r++) if (take[r]) sel[r]=d; end
        d=d+1; k=k+1; if (k==N || rfree==0) begin st=any?TAIL:FIN; w=4'(MT+2); end end
      TAIL: begin w=w-1; if (w==0) begin
        mn='1; for (int r=0;r<N;r++) if (!rfree[r] && val[r][sel[r]]<mn) mn=val[r][sel[r]];
        for (int r=0;r<N;r++) begin
          if (!rfree[r]) begin val[r][sel[r]]-=mn; if (val[r][sel[r]]==0) nz[sel[r]][r]=0; end
          cfg_c[r]=rfree[r]?9'(N):{1'b0,IW'(IW'(r)+sel[r])}; end
        cfg_w=mn; cfg_v=1; t=t+1; st=HEAD; end end
      FIN: done=1;
      default:;
    endcase
  end
endmodule
