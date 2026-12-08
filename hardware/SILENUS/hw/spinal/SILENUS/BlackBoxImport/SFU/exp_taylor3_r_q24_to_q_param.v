`timescale 1ns/1ps

// Convert the Q0.24 range-reduction residue to Q0.FRAC_W.
// FRAC_W is intended to be in [20, 30].  Narrowing uses round-to-nearest-even;
// a rounded value of 1.0 is renormalized to r=0 and n=n+1.
module exp_taylor3_r_q24_to_q_param #(
    parameter integer FRAC_W = 30
) (
    input  wire [23:0]       r_q24,
    input  wire [5:0]        n_in,
    output wire [FRAC_W-1:0] r_q,
    output wire [5:0]        n_out
);
    function sticky_below_drop;
        input [23:0] value;
        integer i;
        begin
            sticky_below_drop = 1'b0;
            for (i = 0; i < 24; i = i + 1) begin
                if (i < (24 - FRAC_W - 1))
                    sticky_below_drop = sticky_below_drop | value[i];
            end
        end
    endfunction

    generate
        if (FRAC_W >= 24) begin : g_extend
            assign r_q = {r_q24, {(FRAC_W - 24){1'b0}}};
            assign n_out = n_in;
        end else begin : g_round
            localparam integer DROP = 24 - FRAC_W;

            wire [FRAC_W-1:0] truncated = r_q24[23:DROP];
            wire              guard_bit = r_q24[DROP-1];
            wire              sticky_bit = sticky_below_drop(r_q24);
            wire              round_up = guard_bit
                                       && (sticky_bit || truncated[0]);
            wire [FRAC_W:0] rounded = {1'b0, truncated}
                                          + {{FRAC_W{1'b0}}, round_up};

            assign r_q = rounded[FRAC_W]
                       ? {FRAC_W{1'b0}}
                       : rounded[FRAC_W-1:0];
            assign n_out = n_in + {{5{1'b0}}, rounded[FRAC_W]};
        end
    endgenerate
endmodule
