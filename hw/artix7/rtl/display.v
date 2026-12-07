// Class extraction + on-board display (LEDs, 7-segment, 16x2 LCD) for EDGE Artix-7.
`timescale 1ns/1ps

// Turn the accelerator output words into a class index (0..15).
// N_OUT == 1  -> output already is the index (TopK in hardware)
// N_OUT >  1  -> argmax over N_OUT logits (signed/unsigned)
module class_from_output #(
    parameter integer OUT_W = 8,
    parameter integer OUT_WORDS = 1,
    parameter integer ELEM_W = 8,
    parameter integer ELEMS_PER_WORD = 1,
    parameter integer SIGNED = 0
)(
    input  wire                        clk,
    input  wire                        start,
    input  wire [OUT_W*OUT_WORDS-1:0]  outv,
    output reg  [3:0]                  cls = 4'd0,
    output reg                         valid = 1'b0
);
    localparam integer N_OUT = OUT_WORDS * ELEMS_PER_WORD;
    reg        running = 1'b0;
    reg [7:0]  k = 0;
    reg [ELEM_W-1:0] best = 0;
    reg [3:0]  best_i = 0;

    function [ELEM_W-1:0] elem(input [7:0] idx);
        integer w, e;
        begin
            w = idx / ELEMS_PER_WORD; e = idx % ELEMS_PER_WORD;
            elem = outv[w*OUT_W + e*ELEM_W +: ELEM_W];
        end
    endfunction
    function greater(input [ELEM_W-1:0] a, input [ELEM_W-1:0] b);
        greater = SIGNED ? ($signed(a) > $signed(b)) : (a > b);
    endfunction

    always @(posedge clk) begin
        valid <= 1'b0;
        if (start) begin
            if (N_OUT == 1) begin cls <= elem(0); valid <= 1'b1; end
            else begin running <= 1'b1; k <= 1; best <= elem(0); best_i <= 0; end
        end else if (running) begin
            if (greater(elem(k), best)) begin best <= elem(k); best_i <= k[3:0]; end
            if (k == N_OUT - 1) begin
                running <= 1'b0; valid <= 1'b1;
                cls <= greater(elem(k), best) ? k[3:0] : best_i;
            end else k <= k + 1'b1;
        end
    end
endmodule


// 4-digit common-anode display: digit enables active high, segments active low.
// Shows "C  n" (class n) on the left/right digits, multiplexed at ~1 kHz.
module seg7_class #(
    parameter integer CLK_HZ = 100_000_000
)(
    input  wire       clk,
    input  wire [3:0] cls,
    input  wire       have,
    output reg  [7:0] seg = 8'hFF,          // {dp,g,f,e,d,c,b,a} -> pins Seven_Seg[7:0]
    output reg  [3:0] digit = 4'b0000       // digit[0] = left
);
    localparam integer DIV = CLK_HZ / 4000;
    reg [$clog2(DIV)-1:0] cnt = 0;
    reg [1:0] sel = 0;
    always @(posedge clk) begin
        if (cnt == DIV - 1) begin cnt <= 0; sel <= sel + 1'b1; end else cnt <= cnt + 1'b1;
    end
    function [6:0] hex7(input [3:0] v);  // returns {g,f,e,d,c,b,a}, 1 = on
        case (v)
            4'h0: hex7 = 7'b0111111; 4'h1: hex7 = 7'b0000110; 4'h2: hex7 = 7'b1011011;
            4'h3: hex7 = 7'b1001111; 4'h4: hex7 = 7'b1100110; 4'h5: hex7 = 7'b1101101;
            4'h6: hex7 = 7'b1111101; 4'h7: hex7 = 7'b0000111; 4'h8: hex7 = 7'b1111111;
            4'h9: hex7 = 7'b1101111; default: hex7 = 7'b1000000;   // '-'
        endcase
    endfunction
    always @(posedge clk) begin
        case (sel)
            2'd0: begin digit <= 4'b0001; seg <= ~{1'b0, 7'b0111001}; end      // 'C'
            2'd3: begin digit <= 4'b1000; seg <= ~{1'b0, have ? hex7(cls) : 7'b1000000}; end
            default: begin digit <= 4'b0000; seg <= 8'hFF; end
        endcase
    end
endmodule


// HD44780 16x2 LCD, 8-bit bus, RW tied to GND (write only, fixed delays).
// Line 1: "Class: <name>"   Line 2: "FINN XC7A50T" or the build tag.
module lcd_class #(
    parameter integer CLK_HZ = 100_000_000
)(
    input  wire       clk,
    input  wire       rst,
    input  wire [3:0] cls,
    input  wire       have,
    input  wire       update,               // pulse: redraw
    output reg        lcd_rs = 1'b0,
    output reg        lcd_e  = 1'b0,
    output reg  [7:0] lcd_data = 8'h00
);
    localparam integer US = CLK_HZ / 1_000_000;
    localparam [31:0] T_PWRUP = 50_000 * US, T_CMD = 60 * US, T_CLR = 2_000 * US, T_E = 1 * US;

    // 34 transfers: 0..3 init, 4 = line1 addr, 5..20 line1, 21 = line2 addr, 22..37 line2
    function [8:0] item(input [5:0] i, input [3:0] c, input h);   // {rs, byte}
        reg [8*16-1:0] l1, l2;
        reg [8*10-1:0] nm;
        begin
            case (c)
                4'd0: nm = "airplane  "; 4'd1: nm = "automobile"; 4'd2: nm = "bird      ";
                4'd3: nm = "cat       "; 4'd4: nm = "deer      "; 4'd5: nm = "dog       ";
                4'd6: nm = "frog      "; 4'd7: nm = "horse     "; 4'd8: nm = "ship      ";
                4'd9: nm = "truck     "; default: nm = "?         ";
            endcase
            l1 = h ? {"Class:", nm} : "Waiting for img ";
            l2 = "FINN on XC7A50T ";
            case (i)
                6'd0: item = {1'b0, 8'h38};      // 8-bit, 2 lines
                6'd1: item = {1'b0, 8'h0C};      // display on, no cursor
                6'd2: item = {1'b0, 8'h06};      // entry mode
                6'd3: item = {1'b0, 8'h01};      // clear
                6'd4: item = {1'b0, 8'h80};      // line 1
                6'd21: item = {1'b0, 8'hC0};     // line 2
                default:
                    if (i >= 5 && i <= 20) item = {1'b1, l1[(20 - i)*8 +: 8]};
                    else                  item = {1'b1, l2[(37 - i)*8 +: 8]};
            endcase
        end
    endfunction

    reg [5:0]  idx = 0;
    reg [31:0] t = 0;
    reg [1:0]  ph = 0;          // 0 wait, 1 setup, 2 E high, 3 E low/hold
    reg        inited = 1'b0, dirty = 1'b1;
    reg [8:0]  cur;

    always @(posedge clk) begin
        if (update) dirty <= 1'b1;
        if (rst) begin
            idx <= 0; t <= 0; ph <= 0; inited <= 1'b0; dirty <= 1'b1; lcd_e <= 1'b0;
        end else case (ph)
            2'd0: begin                                   // power-up wait / idle
                if (!inited) begin
                    if (t == T_PWRUP) begin t <= 0; idx <= 0; ph <= 1; end else t <= t + 1;
                end else if (dirty) begin dirty <= 1'b0; idx <= 4; ph <= 1; t <= 0; end
            end
            2'd1: begin
                cur = item(idx, cls, have);
                lcd_rs <= cur[8]; lcd_data <= cur[7:0];
                if (t == T_E) begin t <= 0; lcd_e <= 1'b1; ph <= 2; end else t <= t + 1;
            end
            2'd2: if (t == T_E) begin t <= 0; lcd_e <= 1'b0; ph <= 3; end else t <= t + 1;
            2'd3: if (t == ((idx == 3) ? T_CLR : T_CMD)) begin
                      t <= 0;
                      if (idx == 37) begin inited <= 1'b1; ph <= 0; end
                      else begin idx <= idx + 1'b1; ph <= 1; end
                  end else t <= t + 1;
        endcase
    end
endmodule
