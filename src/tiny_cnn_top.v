`timescale 1ns / 1ps

module tiny_cnn_top (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       start,
    input  wire [7:0] pixel_in,
    input  wire       pixel_valid,
    output reg  [3:0] class_out,
    output reg        done
);

    `include "weights_const.vh"

    localparam S_IDLE     = 3'd0;
    localparam S_STREAM   = 3'd1;
    localparam S_FC       = 3'd2;
    localparam S_FC_DRAIN = 3'd3;
    localparam S_ARGMAX   = 3'd4;
    localparam S_DONE     = 3'd5;

    reg [2:0] state;
    reg [2:0] cur_r;
    reg [2:0] cur_c;

    reg [2:0] s0_r, s1_r, s2_r;
    reg [2:0] s0_c, s1_c, s2_c;
    reg       s0_en, s1_en, s2_en;
    reg       s0_fdone, s1_fdone, s2_fdone;

    reg [4:0] fc_cnt;
    reg       fc_pipe_valid;

    reg signed [8:0]  line_buf [0:18];
    reg signed [11:0] pool_buf [0:17];
    reg signed [23:0] fc_acc   [0:9];

    wire signed [8:0] p0 = line_buf[18];
    wire signed [8:0] p1 = line_buf[17];
    wire signed [8:0] p2 = line_buf[16];
    wire signed [8:0] p3 = line_buf[10];
    wire signed [8:0] p4 = line_buf[9];
    wire signed [8:0] p5 = line_buf[8];
    wire signed [8:0] p6 = line_buf[2];
    wire signed [8:0] p7 = line_buf[1];
    wire signed [8:0] p8 = line_buf[0];

    wire win_valid   = s0_en && (s0_r >= 3'd2) && (s0_c >= 3'd2);
    wire win_nonzero = (|{p0, p1, p2, p3, p4, p5, p6, p7, p8});
    wire conv_active = win_valid && win_nonzero;

    // Stage 1: Input Zero-Skipping + Multiplier
    wire signed [17:0] f0_m0_w = (conv_active && (p0 != 9'sd0)) ? (p0 * CONV_F0_W0) : 18'sd0;
    wire signed [17:0] f0_m1_w = (conv_active && (p1 != 9'sd0)) ? (p1 * CONV_F0_W1) : 18'sd0;
    wire signed [17:0] f0_m2_w = (conv_active && (p2 != 9'sd0)) ? (p2 * CONV_F0_W2) : 18'sd0;
    wire signed [17:0] f0_m3_w = (conv_active && (p3 != 9'sd0)) ? (p3 * CONV_F0_W3) : 18'sd0;
    wire signed [17:0] f0_m4_w = (conv_active && (p4 != 9'sd0)) ? (p4 * CONV_F0_W4) : 18'sd0;
    wire signed [17:0] f0_m5_w = (conv_active && (p5 != 9'sd0)) ? (p5 * CONV_F0_W5) : 18'sd0;
    wire signed [17:0] f0_m6_w = (conv_active && (p6 != 9'sd0)) ? (p6 * CONV_F0_W6) : 18'sd0;
    wire signed [17:0] f0_m7_w = (conv_active && (p7 != 9'sd0)) ? (p7 * CONV_F0_W7) : 18'sd0;
    wire signed [17:0] f0_m8_w = (conv_active && (p8 != 9'sd0)) ? (p8 * CONV_F0_W8) : 18'sd0;

    wire signed [17:0] f1_m0_w = (conv_active && (p0 != 9'sd0)) ? (p0 * CONV_F1_W0) : 18'sd0;
    wire signed [17:0] f1_m1_w = (conv_active && (p1 != 9'sd0)) ? (p1 * CONV_F1_W1) : 18'sd0;
    wire signed [17:0] f1_m2_w = (conv_active && (p2 != 9'sd0)) ? (p2 * CONV_F1_W2) : 18'sd0;
    wire signed [17:0] f1_m3_w = (conv_active && (p3 != 9'sd0)) ? (p3 * CONV_F1_W3) : 18'sd0;
    wire signed [17:0] f1_m4_w = (conv_active && (p4 != 9'sd0)) ? (p4 * CONV_F1_W4) : 18'sd0;
    wire signed [17:0] f1_m5_w = (conv_active && (p5 != 9'sd0)) ? (p5 * CONV_F1_W5) : 18'sd0;
    wire signed [17:0] f1_m6_w = (conv_active && (p6 != 9'sd0)) ? (p6 * CONV_F1_W6) : 18'sd0;
    wire signed [17:0] f1_m7_w = (conv_active && (p7 != 9'sd0)) ? (p7 * CONV_F1_W7) : 18'sd0;
    wire signed [17:0] f1_m8_w = (conv_active && (p8 != 9'sd0)) ? (p8 * CONV_F1_W8) : 18'sd0;

    reg signed [17:0] f0_m0, f0_m1, f0_m2, f0_m3, f0_m4, f0_m5, f0_m6, f0_m7, f0_m8;
    reg signed [17:0] f1_m0, f1_m1, f1_m2, f1_m3, f1_m4, f1_m5, f1_m6, f1_m7, f1_m8;

    // Stage 2: Adder Tree + ReLU
    wire signed [23:0] mac_f0 = f0_m0 + f0_m1 + f0_m2 + f0_m3 + f0_m4 + f0_m5 + f0_m6 + f0_m7 + f0_m8;
    wire signed [23:0] mac_f1 = f1_m0 + f1_m1 + f1_m2 + f1_m3 + f1_m4 + f1_m5 + f1_m6 + f1_m7 + f1_m8;

    wire signed [23:0] relu_raw_f0 = (mac_f0 <= 0) ? 24'sd0 : mac_f0;
    wire signed [23:0] relu_raw_f1 = (mac_f1 <= 0) ? 24'sd0 : mac_f1;

    reg signed [11:0] relu_f0_reg;
    reg signed [11:0] relu_f1_reg;

    // Stage 3: MaxPool Index & Update
    wire [2:0] out_r       = s2_r - 3'd2;
    wire [2:0] out_c       = s2_c - 3'd2;
    wire [3:0] pool_idx_f0 = ({2'b00, out_r[2:1]} * 4'd3) + {2'b00, out_c[2:1]};
    wire [4:0] pool_idx_f1 = 5'd9 + {1'b0, pool_idx_f0};

    // FC Layer Pipeline
    wire signed [11:0] fc_act_val = pool_buf[fc_cnt];
    wire               fc_nonzero = (fc_act_val != 12'sd0);

    reg signed [7:0] w_fc [0:9];
    always @(*) begin
        case (fc_cnt)
            5'd0:  begin w_fc[0]=FC_C0_W0;  w_fc[1]=FC_C1_W0;  w_fc[2]=FC_C2_W0;  w_fc[3]=FC_C3_W0;  w_fc[4]=FC_C4_W0;  w_fc[5]=FC_C5_W0;  w_fc[6]=FC_C6_W0;  w_fc[7]=FC_C7_W0;  w_fc[8]=FC_C8_W0;  w_fc[9]=FC_C9_W0;  end
            5'd1:  begin w_fc[0]=FC_C0_W1;  w_fc[1]=FC_C1_W1;  w_fc[2]=FC_C2_W1;  w_fc[3]=FC_C3_W1;  w_fc[4]=FC_C4_W1;  w_fc[5]=FC_C5_W1;  w_fc[6]=FC_C6_W1;  w_fc[7]=FC_C7_W1;  w_fc[8]=FC_C8_W1;  w_fc[9]=FC_C9_W1;  end
            5'd2:  begin w_fc[0]=FC_C0_W2;  w_fc[1]=FC_C1_W2;  w_fc[2]=FC_C2_W2;  w_fc[3]=FC_C3_W2;  w_fc[4]=FC_C4_W2;  w_fc[5]=FC_C5_W2;  w_fc[6]=FC_C6_W2;  w_fc[7]=FC_C7_W2;  w_fc[8]=FC_C8_W2;  w_fc[9]=FC_C9_W2;  end
            5'd3:  begin w_fc[0]=FC_C0_W3;  w_fc[1]=FC_C1_W3;  w_fc[2]=FC_C2_W3;  w_fc[3]=FC_C3_W3;  w_fc[4]=FC_C4_W3;  w_fc[5]=FC_C5_W3;  w_fc[6]=FC_C6_W3;  w_fc[7]=FC_C7_W3;  w_fc[8]=FC_C8_W3;  w_fc[9]=FC_C9_W3;  end
            5'd4:  begin w_fc[0]=FC_C0_W4;  w_fc[1]=FC_C1_W4;  w_fc[2]=FC_C2_W4;  w_fc[3]=FC_C3_W4;  w_fc[4]=FC_C4_W4;  w_fc[5]=FC_C5_W4;  w_fc[6]=FC_C6_W4;  w_fc[7]=FC_C7_W4;  w_fc[8]=FC_C8_W4;  w_fc[9]=FC_C9_W4;  end
            5'd5:  begin w_fc[0]=FC_C0_W5;  w_fc[1]=FC_C1_W5;  w_fc[2]=FC_C2_W5;  w_fc[3]=FC_C3_W5;  w_fc[4]=FC_C4_W5;  w_fc[5]=FC_C5_W5;  w_fc[6]=FC_C6_W5;  w_fc[7]=FC_C7_W5;  w_fc[8]=FC_C8_W5;  w_fc[9]=FC_C9_W5;  end
            5'd6:  begin w_fc[0]=FC_C0_W6;  w_fc[1]=FC_C1_W6;  w_fc[2]=FC_C2_W6;  w_fc[3]=FC_C3_W6;  w_fc[4]=FC_C4_W6;  w_fc[5]=FC_C5_W6;  w_fc[6]=FC_C6_W6;  w_fc[7]=FC_C7_W6;  w_fc[8]=FC_C8_W6;  w_fc[9]=FC_C9_W6;  end
            5'd7:  begin w_fc[0]=FC_C0_W7;  w_fc[1]=FC_C1_W7;  w_fc[2]=FC_C2_W7;  w_fc[3]=FC_C3_W7;  w_fc[4]=FC_C4_W7;  w_fc[5]=FC_C5_W7;  w_fc[6]=FC_C6_W7;  w_fc[7]=FC_C7_W7;  w_fc[8]=FC_C8_W7;  w_fc[9]=FC_C9_W7;  end
            5'd8:  begin w_fc[0]=FC_C0_W8;  w_fc[1]=FC_C1_W8;  w_fc[2]=FC_C2_W8;  w_fc[3]=FC_C3_W8;  w_fc[4]=FC_C4_W8;  w_fc[5]=FC_C5_W8;  w_fc[6]=FC_C6_W8;  w_fc[7]=FC_C7_W8;  w_fc[8]=FC_C8_W8;  w_fc[9]=FC_C9_W8;  end
            5'd9:  begin w_fc[0]=FC_C0_W9;  w_fc[1]=FC_C1_W9;  w_fc[2]=FC_C2_W9;  w_fc[3]=FC_C3_W9;  w_fc[4]=FC_C4_W9;  w_fc[5]=FC_C5_W9;  w_fc[6]=FC_C6_W9;  w_fc[7]=FC_C7_W9;  w_fc[8]=FC_C8_W9;  w_fc[9]=FC_C9_W9;  end
            5'd10: begin w_fc[0]=FC_C0_W10; w_fc[1]=FC_C1_W10; w_fc[2]=FC_C2_W10; w_fc[3]=FC_C3_W10; w_fc[4]=FC_C4_W10; w_fc[5]=FC_C5_W10; w_fc[6]=FC_C6_W10; w_fc[7]=FC_C7_W10; w_fc[8]=FC_C8_W10; w_fc[9]=FC_C9_W10; end
            5'd11: begin w_fc[0]=FC_C0_W11; w_fc[1]=FC_C1_W11; w_fc[2]=FC_C2_W11; w_fc[3]=FC_C3_W11; w_fc[4]=FC_C4_W11; w_fc[5]=FC_C5_W11; w_fc[6]=FC_C6_W11; w_fc[7]=FC_C7_W11; w_fc[8]=FC_C8_W11; w_fc[9]=FC_C9_W11; end
            5'd12: begin w_fc[0]=FC_C0_W12; w_fc[1]=FC_C1_W12; w_fc[2]=FC_C2_W12; w_fc[3]=FC_C3_W12; w_fc[4]=FC_C4_W12; w_fc[5]=FC_C5_W12; w_fc[6]=FC_C6_W12; w_fc[7]=FC_C7_W12; w_fc[8]=FC_C8_W12; w_fc[9]=FC_C9_W12; end
            5'd13: begin w_fc[0]=FC_C0_W13; w_fc[1]=FC_C1_W13; w_fc[2]=FC_C2_W13; w_fc[3]=FC_C3_W13; w_fc[4]=FC_C4_W13; w_fc[5]=FC_C5_W13; w_fc[6]=FC_C6_W13; w_fc[7]=FC_C7_W13; w_fc[8]=FC_C8_W13; w_fc[9]=FC_C9_W13; end
            5'd14: begin w_fc[0]=FC_C0_W14; w_fc[1]=FC_C1_W14; w_fc[2]=FC_C2_W14; w_fc[3]=FC_C3_W14; w_fc[4]=FC_C4_W14; w_fc[5]=FC_C5_W14; w_fc[6]=FC_C6_W14; w_fc[7]=FC_C7_W14; w_fc[8]=FC_C8_W14; w_fc[9]=FC_C9_W14; end
            5'd15: begin w_fc[0]=FC_C0_W15; w_fc[1]=FC_C1_W15; w_fc[2]=FC_C2_W15; w_fc[3]=FC_C3_W15; w_fc[4]=FC_C4_W15; w_fc[5]=FC_C5_W15; w_fc[6]=FC_C6_W15; w_fc[7]=FC_C7_W15; w_fc[8]=FC_C8_W15; w_fc[9]=FC_C9_W15; end
            5'd16: begin w_fc[0]=FC_C0_W16; w_fc[1]=FC_C1_W16; w_fc[2]=FC_C2_W16; w_fc[3]=FC_C3_W16; w_fc[4]=FC_C4_W16; w_fc[5]=FC_C5_W16; w_fc[6]=FC_C6_W16; w_fc[7]=FC_C7_W16; w_fc[8]=FC_C8_W16; w_fc[9]=FC_C9_W16; end
            5'd17: begin w_fc[0]=FC_C0_W17; w_fc[1]=FC_C1_W17; w_fc[2]=FC_C2_W17; w_fc[3]=FC_C3_W17; w_fc[4]=FC_C4_W17; w_fc[5]=FC_C5_W17; w_fc[6]=FC_C6_W17; w_fc[7]=FC_C7_W17; w_fc[8]=FC_C8_W17; w_fc[9]=FC_C9_W17; end
            default: begin w_fc[0]=0; w_fc[1]=0; w_fc[2]=0; w_fc[3]=0; w_fc[4]=0; w_fc[5]=0; w_fc[6]=0; w_fc[7]=0; w_fc[8]=0; w_fc[9]=0; end
        endcase
    end

    reg signed [19:0] fc_prod [0:9];

    reg [3:0] best_cls;
    reg signed [23:0] max_score;
    integer k;
    always @(*) begin
        best_cls  = 4'd0;
        max_score = fc_acc[0];
        for (k = 1; k < 10; k = k + 1) begin
            if (fc_acc[k] > max_score) begin
                max_score = fc_acc[k];
                best_cls  = k[3:0];
            end
        end
    end

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= S_IDLE;
            cur_r         <= 3'd0;
            cur_c         <= 3'd0;
            s0_r          <= 3'd0; s1_r <= 3'd0; s2_r <= 3'd0;
            s0_c          <= 3'd0; s1_c <= 3'd0; s2_c <= 3'd0;
            s0_en         <= 1'b0; s1_en <= 1'b0; s2_en <= 1'b0;
            s0_fdone      <= 1'b0; s1_fdone <= 1'b0; s2_fdone <= 1'b0;
            fc_cnt        <= 5'd0;
            fc_pipe_valid <= 1'b0;
            class_out     <= 4'd0;
            done          <= 1'b0;
            relu_f0_reg   <= 12'sd0;
            relu_f1_reg   <= 12'sd0;
            f0_m0 <= 0; f0_m1 <= 0; f0_m2 <= 0; f0_m3 <= 0; f0_m4 <= 0; f0_m5 <= 0; f0_m6 <= 0; f0_m7 <= 0; f0_m8 <= 0;
            f1_m0 <= 0; f1_m1 <= 0; f1_m2 <= 0; f1_m3 <= 0; f1_m4 <= 0; f1_m5 <= 0; f1_m6 <= 0; f1_m7 <= 0; f1_m8 <= 0;
            for (i = 0; i < 19; i = i + 1) line_buf[i] <= 9'sd0;
            for (i = 0; i < 18; i = i + 1) pool_buf[i] <= 12'sd0;
            for (i = 0; i < 10; i = i + 1) begin
                fc_acc[i]  <= 24'sd0;
                fc_prod[i] <= 20'sd0;
            end
        end else begin
            done  <= 1'b0;
            s0_en <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        cur_r         <= 3'd0;
                        cur_c         <= 3'd0;
                        s0_r          <= 3'd0; s1_r <= 3'd0; s2_r <= 3'd0;
                        s0_c          <= 3'd0; s1_c <= 3'd0; s2_c <= 3'd0;
                        s0_en         <= 1'b0; s1_en <= 1'b0; s2_en <= 1'b0;
                        s0_fdone      <= 1'b0; s1_fdone <= 1'b0; s2_fdone <= 1'b0;
                        fc_cnt        <= 5'd0;
                        fc_pipe_valid <= 1'b0;
                        state         <= S_STREAM;
                        for (i = 0; i < 18; i = i + 1) pool_buf[i] <= 12'sd0;
                        for (i = 0; i < 10; i = i + 1) begin
                            fc_acc[i]  <= 24'sd0;
                            fc_prod[i] <= 20'sd0;
                        end
                    end
                end

                S_STREAM: begin
                    f0_m0 <= f0_m0_w; f0_m1 <= f0_m1_w; f0_m2 <= f0_m2_w;
                    f0_m3 <= f0_m3_w; f0_m4 <= f0_m4_w; f0_m5 <= f0_m5_w;
                    f0_m6 <= f0_m6_w; f0_m7 <= f0_m7_w; f0_m8 <= f0_m8_w;

                    f1_m0 <= f1_m0_w; f1_m1 <= f1_m1_w; f1_m2 <= f1_m2_w;
                    f1_m3 <= f1_m3_w; f1_m4 <= f1_m4_w; f1_m5 <= f1_m5_w;
                    f1_m6 <= f1_m6_w; f1_m7 <= f1_m7_w; f1_m8 <= f1_m8_w;

                    s1_r     <= s0_r;
                    s1_c     <= s0_c;
                    s1_en    <= conv_active;
                    s1_fdone <= s0_fdone;

                    relu_f0_reg <= relu_raw_f0[18:7];
                    relu_f1_reg <= relu_raw_f1[18:7];

                    s2_r     <= s1_r;
                    s2_c     <= s1_c;
                    s2_en    <= s1_en;
                    s2_fdone <= s1_fdone;

                    if (s2_en) begin
                        if (relu_f0_reg > pool_buf[pool_idx_f0])
                            pool_buf[pool_idx_f0] <= relu_f0_reg;
                        if (relu_f1_reg > pool_buf[pool_idx_f1])
                            pool_buf[pool_idx_f1] <= relu_f1_reg;
                    end

                    if (s2_fdone) begin
                        state <= S_FC;
                    end else if (pixel_valid && !s0_fdone) begin
                        for (i = 18; i > 0; i = i - 1) begin
                            line_buf[i] <= line_buf[i-1];
                        end
                        line_buf[0] <= {1'b0, pixel_in};

                        s0_r  <= cur_r;
                        s0_c  <= cur_c;
                        s0_en <= 1'b1;

                        if (cur_c == 3'd7) begin
                            cur_c <= 3'd0;
                            if (cur_r == 3'd7) begin
                                s0_fdone <= 1'b1;
                            end else begin
                                cur_r <= cur_r + 3'd1;
                            end
                        end else begin
                            cur_c <= cur_c + 3'd1;
                        end
                    end
                end

                S_FC: begin
                    fc_pipe_valid <= fc_nonzero;
                    for (i = 0; i < 10; i = i + 1) begin
                        fc_prod[i] <= fc_nonzero ? (fc_act_val * w_fc[i]) : 20'sd0;
                    end

                    if (fc_pipe_valid) begin
                        for (i = 0; i < 10; i = i + 1) begin
                            fc_acc[i] <= fc_acc[i] + {{4{fc_prod[i][19]}}, fc_prod[i]};
                        end
                    end

                    if (fc_cnt == 5'd17) begin
                        fc_cnt <= 5'd0;
                        state  <= S_FC_DRAIN;
                    end else begin
                        fc_cnt <= fc_cnt + 5'd1;
                    end
                end

                S_FC_DRAIN: begin
                    if (fc_pipe_valid) begin
                        for (i = 0; i < 10; i = i + 1) begin
                            fc_acc[i] <= fc_acc[i] + {{4{fc_prod[i][19]}}, fc_prod[i]};
                        end
                    end
                    fc_pipe_valid <= 1'b0;
                    state         <= S_ARGMAX;
                end

                S_ARGMAX: begin
                    class_out <= best_cls;
                    state     <= S_DONE;
                end

                S_DONE: begin
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
