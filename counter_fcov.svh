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
