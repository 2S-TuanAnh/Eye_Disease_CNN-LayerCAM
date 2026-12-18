module RESET_SYNCHRONIZER (
    input  wire CLK,
    input  wire RESET_N,
    output wire RST
);
    reg [1:0] reset_sync_shift;

    always @(posedge CLK or negedge RESET_N) begin
        if (!RESET_N)
            reset_sync_shift <= 2'b11;
        else
            reset_sync_shift <= {reset_sync_shift[0], 1'b0};
    end

    assign RST = reset_sync_shift[1];
endmodule
