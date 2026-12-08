`timescale 1ns/1ps

// Parameterized registered first Estrin layer for:
//   2^-r ~= (1 - C1*r) + r^2*(C2 - C3*r).
module exp_taylor3_estrin_stage1_pipe_param #(
    parameter integer FRAC_W = 30
) (
    input  wire                  clk,
    input  wire [FRAC_W-1:0]     r_q,
    output reg  [FRAC_W-1:0]     r2_q,
    output reg  [FRAC_W:0]       base_q,
    output reg  [FRAC_W-3:0]     inner_q
);
    localparam [31:0] C1_Q30 = 32'h2c5c85fe;
    localparam [31:0] C2_Q30 = 32'h0f5fdf00;
    localparam [31:0] C3_Q30 = 32'h038d611b;

    function [FRAC_W-1:0] quantize_q30;
        input [31:0] value_q30;
        integer drop;
        integer i;
        reg [31:0] truncated;
        reg guard_bit;
        reg sticky_bit;
        begin
            drop = 30 - FRAC_W;
            truncated = value_q30;
            guard_bit = 1'b0;
            sticky_bit = 1'b0;

            if (drop > 0) begin
                truncated = value_q30 >> drop;
                guard_bit = value_q30[drop-1];
                for (i = 0; i < 30; i = i + 1) begin
                    if (i < (drop - 1))
                        sticky_bit = sticky_bit | value_q30[i];
                end
            end

            quantize_q30 = truncated[FRAC_W-1:0]
                         + ((guard_bit
                             && (sticky_bit || truncated[0]))
                            ? {{(FRAC_W-1){1'b0}}, 1'b1}
                            : {FRAC_W{1'b0}});
        end
    endfunction

    function [FRAC_W:0] rne_shift_frac;
        input [(2*FRAC_W)-1:0] value_q2;
        reg [FRAC_W:0] truncated;
        reg guard_bit;
        reg sticky_bit;
        begin
            truncated = {1'b0, value_q2[(2*FRAC_W)-1:FRAC_W]};
            guard_bit = value_q2[FRAC_W-1];
            sticky_bit = |value_q2[FRAC_W-2:0];
            rne_shift_frac = truncated
                           + ((guard_bit
                               && (sticky_bit || truncated[0]))
                              ? {{FRAC_W{1'b0}}, 1'b1}
                              : {(FRAC_W+1){1'b0}});
        end
    endfunction

    localparam [FRAC_W:0]   ONE_Q = {1'b1, {FRAC_W{1'b0}}};
    localparam [FRAC_W-1:0] C1_Q = quantize_q30(C1_Q30);
    localparam [FRAC_W-1:0] C2_Q = quantize_q30(C2_Q30);
    localparam [FRAC_W-1:0] C3_Q = quantize_q30(C3_Q30);

    wire [(2*FRAC_W)-1:0] r2_product = r_q * r_q;
    wire [(2*FRAC_W)-1:0] term1_product = C1_Q * r_q;
    wire [(2*FRAC_W)-1:0] c3r_product = C3_Q * r_q;

    wire [FRAC_W:0] r2_rounded = rne_shift_frac(r2_product);
    wire [FRAC_W:0] term1_q = rne_shift_frac(term1_product);
    wire [FRAC_W:0] c3r_q = rne_shift_frac(c3r_product);
    wire [FRAC_W:0] base_w = ONE_Q - term1_q;
    wire [FRAC_W-1:0] inner_w = C2_Q - c3r_q[FRAC_W-1:0];

    // Data registers intentionally have no reset; valid controls their use.
    always @(posedge clk) begin
        r2_q <= r2_rounded[FRAC_W-1:0];
        base_q <= base_w;
        inner_q <= inner_w[FRAC_W-3:0];
    end
endmodule
