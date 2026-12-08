`timescale 1ns/1ps

// Shared range-reduction block for the SFU_v2 Taylor implementations.
// Combinational range reduction for non-positive FP16 inputs:
//   -x*log2(e) = n + r, with r in unsigned Q0.24.
// Special results are compressed to two bits to reduce pipeline registers.
module exp_fp16_range_reduce_v2 (
    input  wire [15:0] x_fp16,
    output reg  [1:0]  special_code,
    output reg  [5:0]  n,
    output reg  [23:0] r_q24
);
    localparam [1:0] SPECIAL_NORMAL = 2'b00;
    localparam [1:0] SPECIAL_ZERO   = 2'b01;
    localparam [1:0] SPECIAL_ONE    = 2'b10;
    localparam [1:0] SPECIAL_QNAN   = 2'b11;

    localparam [29:0] LOG2E_Q24 = 30'd24204406;

    reg [29:0] abs_x_q24;
    reg [59:0] q_product_q48;
    reg [35:0] q_truncated_q24;
    reg [35:0] q_rounded_q24;
    reg        q_guard;
    reg        q_sticky;

    always @* begin
        special_code = SPECIAL_NORMAL;
        n = 6'd0;
        r_q24 = 24'd0;
        abs_x_q24 = 30'd0;
        q_product_q48 = 60'd0;
        q_truncated_q24 = 36'd0;
        q_rounded_q24 = 36'd0;
        q_guard = 1'b0;
        q_sticky = 1'b0;

        if (x_fp16[14:0] == 15'd0) begin
            special_code = SPECIAL_ONE;
        end else if (x_fp16[14:10] == 5'h1f) begin
            if (x_fp16[15] && (x_fp16[9:0] == 10'd0))
                special_code = SPECIAL_ZERO;
            else
                special_code = SPECIAL_QNAN;
        end else if (!x_fp16[15]) begin
            special_code = SPECIAL_QNAN;
        end else if (x_fp16[14:0] >= 15'h4c56) begin
            special_code = SPECIAL_ZERO;
        end else begin
            if (x_fp16[14:10] == 5'd0)
                abs_x_q24 = {20'd0, x_fp16[9:0]};
            else
                abs_x_q24 = {19'd0, 1'b1, x_fp16[9:0]}
                            << (x_fp16[14:10] - 1'b1);

            q_product_q48 = abs_x_q24 * LOG2E_Q24;
            q_truncated_q24 = q_product_q48[59:24];
            q_guard = q_product_q48[23];
            q_sticky = |q_product_q48[22:0];
            q_rounded_q24 = q_truncated_q24
                          + ((q_guard && (q_sticky || q_truncated_q24[0]))
                             ? 36'd1 : 36'd0);
            n = q_rounded_q24[29:24];
            r_q24 = q_rounded_q24[23:0];
        end
    end
endmodule
