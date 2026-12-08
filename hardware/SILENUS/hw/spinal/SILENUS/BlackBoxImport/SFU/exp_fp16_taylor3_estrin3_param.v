`timescale 1ns/1ps

// Parameterized three-cycle, initiation-interval-one FP16 exp(x)
// approximation for x <= 0.  Supported FRAC_W values are 20 through 30.
module exp_fp16_taylor3_estrin3_param #(
    parameter integer FRAC_W = 30
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        in_valid,
    input  wire [15:0] x_fp16,
    output reg         out_valid,
    output reg  [15:0] y_fp16
);
    localparam [1:0] SPECIAL_NORMAL = 2'b00;
    localparam [1:0] SPECIAL_ZERO   = 2'b01;
    localparam [1:0] SPECIAL_ONE    = 2'b10;
    localparam [1:0] SPECIAL_QNAN   = 2'b11;

    wire [1:0]  reduce_special_code;
    wire [5:0]  reduce_n;
    wire [23:0] reduce_r_q24;

    exp_fp16_range_reduce_v2 u_reduce (
        .x_fp16(x_fp16),
        .special_code(reduce_special_code),
        .n(reduce_n),
        .r_q24(reduce_r_q24)
    );

    wire [FRAC_W-1:0] reduce_r_q;
    wire [5:0]        reduce_n_q;

    exp_taylor3_r_q24_to_q_param #(
        .FRAC_W(FRAC_W)
    ) u_r_convert (
        .r_q24(reduce_r_q24),
        .n_in(reduce_n),
        .r_q(reduce_r_q),
        .n_out(reduce_n_q)
    );

    // Cycle 1 registers.
    reg [FRAC_W-1:0] r_q_s1;
    reg [5:0]        n_s1;
    reg [1:0]        special_code_s1;

    always @(posedge clk) begin
        r_q_s1 <= reduce_r_q;
        n_s1 <= reduce_n_q;
        special_code_s1 <= reduce_special_code;
    end

    // Cycle 2 Estrin layer and aligned metadata.
    wire [FRAC_W-1:0] r2_q_s2;
    wire [FRAC_W:0]   base_q_s2;
    wire [FRAC_W-3:0] inner_q_s2;

    exp_taylor3_estrin_stage1_pipe_param #(
        .FRAC_W(FRAC_W)
    ) u_estrin_stage1 (
        .clk(clk),
        .r_q(r_q_s1),
        .r2_q(r2_q_s2),
        .base_q(base_q_s2),
        .inner_q(inner_q_s2)
    );

    reg [5:0] n_s2;
    reg [1:0] special_code_s2;

    always @(posedge clk) begin
        n_s2 <= n_s1;
        special_code_s2 <= special_code_s1;
    end

    // Cycle 3 combinational final layer and registered output.
    wire [15:0] encoded_value;

    exp_taylor3_finalize_fp16_param #(
        .FRAC_W(FRAC_W)
    ) u_finalize (
        .r2_q(r2_q_s2),
        .base_q(base_q_s2),
        .inner_q(inner_q_s2),
        .n(n_s2),
        .y_fp16(encoded_value)
    );

    reg [15:0] next_value;
    always @* begin
        case (special_code_s2)
            SPECIAL_NORMAL: next_value = encoded_value;
            SPECIAL_ZERO:   next_value = 16'h0000;
            SPECIAL_ONE:    next_value = 16'h3c00;
            SPECIAL_QNAN:   next_value = 16'h7e00;
            default:        next_value = 16'h7e00;
        endcase
    end

    reg [1:0] valid_pipe;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe <= 2'b00;
            out_valid <= 1'b0;
            y_fp16 <= 16'h0000;
        end else begin
            valid_pipe <= {valid_pipe[0], in_valid};
            out_valid <= valid_pipe[1];
            if (valid_pipe[1])
                y_fp16 <= next_value;
        end
    end
endmodule
