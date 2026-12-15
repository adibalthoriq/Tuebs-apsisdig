## Clock Constraint (45.0 ns / ~22.22 MHz)
create_clock -period 45.000 -name sys_clk_pin -waveform {0.000 22.500} [get_ports CLK100MHZ]
