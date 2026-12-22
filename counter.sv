module counter #(
    parameter int WIDTH = 4,
    parameter logic [WIDTH-1:0] MAX_VAL = (WIDTH'(1) << WIDTH) - 1'b1,
    parameter logic [WIDTH-1:0] MID_VAL = (WIDTH > 1) ? (WIDTH'(1) << (WIDTH - 1)) : '0
) (
    input  logic             clk,
    input  logic             rst_n,
    input  logic             en,
    output logic [WIDTH-1:0] count
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            count <= '0;
        end else if (en) begin
            count <= count + 1'b1;
        end
    end

    `include "counter_fcov.svh"

endmodule
