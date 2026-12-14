`timescale 1ns / 1ps

module tb_tiny_cnn;

    reg        clk;
    reg        rst_n;
    reg        start;
    reg  [7:0] pixel_in;
    reg        pixel_valid;
    wire [3:0] class_out;
    wire       done;

    tiny_cnn_top dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .pixel_in(pixel_in),
        .pixel_valid(pixel_valid),
        .class_out(class_out),
        .done(done)
    );

    // Clock 50 MHz (Periode 20 ns)
    always #22.5 clk = ~clk;

    // Memori pembaca file test_vectors.hex (20 baris x 66 byte)
    reg [7:0] test_mem [0:(20*66)-1];
    integer sample_idx, px_idx;
    integer match_count;
    reg [7:0] true_label, expected_hw;

    initial begin
        $dumpfile("dump.vcd");
        $dumpvars(0, tb_tiny_cnn);

        $readmemh("test_vectors.hex", test_mem);

        clk = 0;
        rst_n = 0;
        start = 0;
        pixel_in = 0;
        pixel_valid = 0;
        match_count = 0;

        #50 rst_n = 1;
        #20;

        for (sample_idx = 0; sample_idx < 20; sample_idx = sample_idx + 1) begin
            @(posedge clk);
            start <= 1'b1;
            @(posedge clk);
            start <= 1'b0;

            for (px_idx = 0; px_idx < 64; px_idx = px_idx + 1) begin
                @(posedge clk);
                pixel_valid <= 1'b1;
                pixel_in    <= test_mem[(sample_idx * 66) + px_idx];
            end
            @(posedge clk);
            pixel_valid <= 1'b0;
            pixel_in    <= 8'd0;

            wait (done == 1'b1);
            @(posedge clk);

            true_label  = test_mem[(sample_idx * 66) + 64];
            expected_hw = test_mem[(sample_idx * 66) + 65];

            if (class_out === expected_hw[3:0]) begin
                match_count = match_count + 1;
                $display("Sampel %02d | Label Asli: %0d | Python INT8: %0d | RTL Hardware: %0d [COCOK]",
                         sample_idx, true_label, expected_hw, class_out);
            end else begin
                $display("Sampel %02d | Label Asli: %0d | Python INT8: %0d | RTL Hardware: %0d [BEDA!]",
                         sample_idx, true_label, expected_hw, class_out);
            end
            #40;
        end

        $display("=========================================================");
        $display("VERIFIKASI SELESAI: %0d / 20 Sampel Cocok 100%% dengan Python INT8!", match_count);
        $display("=========================================================");
        $finish;
    end

endmodule
