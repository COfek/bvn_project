// WWFA, rotating start, on a binary plane (Radix, B = 2). The step is always 1, so matchings overlap:
// a new one starts every 2 clocks, when the previous one has left the diagonal it starts from. N/2 sweeps in flight.
module wwfa_bin #(parameter N=256) (
  input logic clk, rst, ld_v, input logic [N-1:0] ld_b,
  output logic cfg_v, output logic [8:0] cfg_c [N], output logic done);
  localparam IW=$clog2(N), H=N/2;
  logic [N-1:0] nz [N]; logic [N-1:0] rf [H], cf [H], take; logic act [H], any [H];
  logic [IW-1:0] d [H], sel [H][N]; logic [IW:0] k [H];
  logic [IW:0] lc; logic loaded, ph, empty, busy; logic [IW-1:0] t;
  always_ff @(posedge clk) begin
    cfg_v=0;
    if (rst) begin loaded=0; lc=0; ph=0; t=0; done=0; for (int s=0;s<H;s++) act[s]=0; end
    else if (!loaded) begin if (ld_v) begin nz[lc[IW-1:0]]=ld_b; lc=lc+1; loaded=(lc==N); end end
    else if (!done) begin
      empty=1; for (int x=0;x<N;x++) if (nz[x]!=0) empty=0;
      if (!ph && !empty) begin : launch automatic int s=int'(t[IW-2:0]);
        act[s]=1; any[s]=0; rf[s]='1; cf[s]='1; d[s]=t; k[s]=0; t=t+1; end
      ph=!ph; busy=0;
      for (int s=0;s<H;s++) if (act[s]) begin
        busy=1; take=nz[d[s]]&rf[s]&cf[s]; nz[d[s]]&=~take; rf[s]&=~take; cf[s]&=~take; cf[s]={cf[s][0],cf[s][N-1:1]};
        if (|take) begin any[s]=1; for (int r=0;r<N;r++) if (take[r]) sel[s][r]=d[s]; end
        d[s]=d[s]+1; k[s]=k[s]+1;
        if (k[s]==N) begin act[s]=0; if (any[s]) begin cfg_v=1;
          for (int r=0;r<N;r++) cfg_c[r]=rf[s][r]?9'(N):{1'b0,IW'(IW'(r)+sel[s][r])}; end end end
      if (empty && !busy) done=1;
    end
  end
endmodule
