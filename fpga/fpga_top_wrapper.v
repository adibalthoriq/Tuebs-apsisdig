// Vendor Top Wrapper untuk Evaluasi FPGA (Nexys A7 / Basys 3)
module fpga_top_wrapper (
    input  wire       CLK100MHZ,
    input  wire       CPU_RESETN,
    input  wire       BTNC,
    input  wire [7:0] SW,
    input  wire       BTNU,
    output wire [3:0] LED,
    output wire       LED_DONE
);
    tiny_cnn_top u_dut (
        .clk         (CLK100MHZ),
        .rst_n       (CPU_RESETN),
        .start       (BTNC),
        .pixel_in    (SW),
        .pixel_valid (BTNU),
        .class_out   (LED),
        .done        (LED_DONE)
    );
endmodule
