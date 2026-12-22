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

    covergroup cg_critical_values @(posedge clk);
        option.per_instance = 1;

        cp_en: coverpoint en;

        cp_count: coverpoint count {
            bins zero     = { '0 };
            bins mid      = { MID_VAL };
            bins max_val  = { MAX_VAL };
            bins wrap_arc = (MAX_VAL => '0);
            bins rst_rec  = ('0 => 1);
        }

        cp_en_at_max: cross cp_en, cp_count;
    endgroup: cg_critical_values

    cg_critical_values cg_inst = new();
endmodule
