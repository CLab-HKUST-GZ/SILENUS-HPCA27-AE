`timescale 1ns/1ps

// Parameterized final Estrin layer and Taylor-range-specific FP16 encoder.
module exp_taylor3_finalize_fp16_param #(
    parameter integer FRAC_W = 30
) (
    input  wire [FRAC_W-1:0] r2_q,
    input  wire [FRAC_W:0]   base_q,
    input  wire [FRAC_W-3:0] inner_q,
    input  wire [5:0]        n,
    output reg  [15:0]       y_fp16
);
    // inner_q has FRAC_W-2 bits, so this multiplier is
    // (FRAC_W-2) x FRAC_W.
    wire [(2*FRAC_W)-3:0] correction_product = inner_q * r2_q;
    wire correction_guard = correction_product[FRAC_W-1];
    wire correction_sticky = |correction_product[FRAC_W-2:0];
    wire correction_round_up = correction_guard
                                  && (correction_sticky
                                      || correction_product[FRAC_W]);

    wire [FRAC_W+1:0] fraction_sum = {1'b0, base_q}
        + {4'b0000, correction_product[(2*FRAC_W)-3:FRAC_W]}
        + {{(FRAC_W+1){1'b0}}, correction_round_up};
    wire [FRAC_W:0] fraction_q = fraction_sum[FRAC_W:0];

    reg        normal_path;
    reg [11:0] rounded_significand;
    reg        guard_bit;
    reg        sticky_bit;
    reg [5:0]  exp_field;

    always @* begin
        y_fp16 = 16'h0000;
        normal_path = 1'b0;
        rounded_significand = 12'd0;
        guard_bit = 1'b0;
        sticky_bit = 1'b0;
        exp_field = 6'd0;

        if (fraction_q != {(FRAC_W+1){1'b0}}) begin
            if (fraction_q[FRAC_W] && (n <= 6'd14)) begin
                normal_path = 1'b1;
                rounded_significand = {1'b0,
                    fraction_q[FRAC_W:FRAC_W-10]};
                guard_bit = fraction_q[FRAC_W-11];
                sticky_bit = |fraction_q[FRAC_W-12:0];
                exp_field = 6'd15 - n;
            end else if (fraction_q[FRAC_W-1] && (n <= 6'd13)) begin
                normal_path = 1'b1;
                rounded_significand = {1'b0,
                    fraction_q[FRAC_W-1:FRAC_W-11]};
                guard_bit = fraction_q[FRAC_W-12];
                sticky_bit = |fraction_q[FRAC_W-13:0];
                exp_field = 6'd14 - n;
            end else if (fraction_q[FRAC_W-2] && (n <= 6'd12)) begin
                normal_path = 1'b1;
                rounded_significand = {1'b0,
                    fraction_q[FRAC_W-2:FRAC_W-12]};
                guard_bit = fraction_q[FRAC_W-13];
                sticky_bit = |fraction_q[FRAC_W-14:0];
                exp_field = 6'd13 - n;
            end else begin
                // For each reachable subnormal n, the following are fixed
                // slices after elaboration; no generic barrel shifter is used.
                case (n)
                    6'd13: begin
                        rounded_significand =
                            fraction_q[FRAC_W:FRAC_W-11];
                        guard_bit = fraction_q[FRAC_W-12];
                        sticky_bit = |fraction_q[FRAC_W-13:0];
                    end
                    6'd14: begin
                        rounded_significand = {1'b0,
                            fraction_q[FRAC_W:FRAC_W-10]};
                        guard_bit = fraction_q[FRAC_W-11];
                        sticky_bit = |fraction_q[FRAC_W-12:0];
                    end
                    6'd15: begin
                        rounded_significand = {2'b00,
                            fraction_q[FRAC_W:FRAC_W-9]};
                        guard_bit = fraction_q[FRAC_W-10];
                        sticky_bit = |fraction_q[FRAC_W-11:0];
                    end
                    6'd16: begin
                        rounded_significand = {3'b000,
                            fraction_q[FRAC_W:FRAC_W-8]};
                        guard_bit = fraction_q[FRAC_W-9];
                        sticky_bit = |fraction_q[FRAC_W-10:0];
                    end
                    6'd17: begin
                        rounded_significand = {4'b0000,
                            fraction_q[FRAC_W:FRAC_W-7]};
                        guard_bit = fraction_q[FRAC_W-8];
                        sticky_bit = |fraction_q[FRAC_W-9:0];
                    end
                    6'd18: begin
                        rounded_significand = {5'b00000,
                            fraction_q[FRAC_W:FRAC_W-6]};
                        guard_bit = fraction_q[FRAC_W-7];
                        sticky_bit = |fraction_q[FRAC_W-8:0];
                    end
                    6'd19: begin
                        rounded_significand = {6'b000000,
                            fraction_q[FRAC_W:FRAC_W-5]};
                        guard_bit = fraction_q[FRAC_W-6];
                        sticky_bit = |fraction_q[FRAC_W-7:0];
                    end
                    6'd20: begin
                        rounded_significand = {7'b0000000,
                            fraction_q[FRAC_W:FRAC_W-4]};
                        guard_bit = fraction_q[FRAC_W-5];
                        sticky_bit = |fraction_q[FRAC_W-6:0];
                    end
                    6'd21: begin
                        rounded_significand = {8'b00000000,
                            fraction_q[FRAC_W:FRAC_W-3]};
                        guard_bit = fraction_q[FRAC_W-4];
                        sticky_bit = |fraction_q[FRAC_W-5:0];
                    end
                    6'd22: begin
                        rounded_significand = {9'b000000000,
                            fraction_q[FRAC_W:FRAC_W-2]};
                        guard_bit = fraction_q[FRAC_W-3];
                        sticky_bit = |fraction_q[FRAC_W-4:0];
                    end
                    6'd23: begin
                        rounded_significand = {10'b0000000000,
                            fraction_q[FRAC_W:FRAC_W-1]};
                        guard_bit = fraction_q[FRAC_W-2];
                        sticky_bit = |fraction_q[FRAC_W-3:0];
                    end
                    6'd24: begin
                        rounded_significand = {11'b00000000000,
                            fraction_q[FRAC_W]};
                        guard_bit = fraction_q[FRAC_W-1];
                        sticky_bit = |fraction_q[FRAC_W-2:0];
                    end
                    default: begin
                        rounded_significand = 12'd0;
                        guard_bit = 1'b0;
                        sticky_bit = 1'b0;
                    end
                endcase
            end

            if (guard_bit && (sticky_bit || rounded_significand[0]))
                rounded_significand = rounded_significand + 12'd1;

            if (normal_path) begin
                if (rounded_significand >= 12'd2048) begin
                    rounded_significand = rounded_significand >> 1;
                    exp_field = exp_field + 6'd1;
                end

                if (exp_field >= 6'd31)
                    y_fp16 = 16'h7c00;
                else
                    y_fp16 = {1'b0, exp_field[4:0],
                              rounded_significand[9:0]};
            end else if (rounded_significand >= 12'd1024) begin
                y_fp16 = 16'h0400;
            end else begin
                y_fp16 = {6'd0, rounded_significand[9:0]};
            end
        end
    end
endmodule
