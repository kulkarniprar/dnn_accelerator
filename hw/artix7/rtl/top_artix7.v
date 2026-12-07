// Top level for the EDGE Artix-7 (XC7A50T-1FTG256C) board.
// 50 MHz oscillator -> MMCM -> CLK_MHZ accelerator clock.
// PC <-USB-UART-> finn_host_if <-AXI-Stream-> FINN stitched IP (finn_design_0).
`timescale 1ns/1ps

module top_artix7 #(
    // filled in by build_vivado.tcl from artix_io.json
    parameter integer IN_W = 24,
    parameter integer IN_WORDS = 1024,
    parameter integer OUT_W = 8,
    parameter integer OUT_WORDS = 1,
    parameter integer OUT_ELEM_W = 8,
    parameter integer OUT_ELEMS_PER_WORD = 1,
    parameter integer OUT_SIGNED = 0,
    parameter integer CLK_MHZ = 100,
    parameter integer BAUD = 2_000_000
)(
    input  wire        clk,             // 50 MHz, N11
    input  wire        pb_reset,        // centre button SW22, active high
    input  wire        usb_uart_rxd,    // FPGA receives (D4)
    output wire        usb_uart_txd,    // FPGA transmits (C4)
    output wire [15:0] led,
    output wire [7:0]  seven_seg,
    output wire [3:0]  digit,
    output wire        lcd_rs,
    output wire        lcd_e,
    output wire [7:0]  lcd_data
);
    localparam integer CLK_HZ = CLK_MHZ * 1_000_000;

    // ---------------- clock + reset ----------------
    wire clk_acc, locked;
`ifdef SIM
    assign clk_acc = clk;
    assign locked = 1'b1;
`else
    wire clkfb, clk_mmcm;
    MMCME2_BASE #(
        .CLKIN1_PERIOD(20.0),
        .DIVCLK_DIVIDE(1),
        .CLKFBOUT_MULT_F(20.0),                    // VCO = 1000 MHz
        .CLKOUT0_DIVIDE_F(1000.0 / CLK_MHZ)
    ) mmcm (
        .CLKIN1(clk), .CLKFBIN(clkfb), .CLKFBOUT(clkfb),
        .CLKOUT0(clk_mmcm), .LOCKED(locked), .RST(1'b0), .PWRDWN(1'b0),
        .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(),
        .CLKOUT3(), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6(), .CLKFBOUTB()
    );
    BUFG bufg_acc (.I(clk_mmcm), .O(clk_acc));
`endif

    reg [3:0] rst_sync = 4'hF;
    always @(posedge clk_acc or negedge locked)
        if (!locked) rst_sync <= 4'hF;
        else rst_sync <= {rst_sync[2:0], pb_reset};
    reg [7:0] rst_cnt = 8'hFF;                     // hold reset for 256 cycles
    always @(posedge clk_acc)
        if (rst_sync[3]) rst_cnt <= 8'hFF;
        else if (rst_cnt != 0) rst_cnt <= rst_cnt - 1'b1;
    wire rst = (rst_cnt != 0);

    // ---------------- UART ----------------
    wire       rx_valid; wire [7:0] rx_data;
    wire       tx_start, tx_busy; wire [7:0] tx_data;
    uart_rx #(.CLKS_PER_BIT(CLK_HZ / BAUD)) u_rx (
        .clk(clk_acc), .rst(rst), .rxd(usb_uart_rxd), .valid(rx_valid), .data(rx_data));
    uart_tx #(.CLKS_PER_BIT(CLK_HZ / BAUD)) u_tx (
        .clk(clk_acc), .rst(rst), .start(tx_start), .data(tx_data), .txd(usb_uart_txd), .busy(tx_busy));

    // ---------------- host interface + FINN ----------------
    wire [IN_W-1:0]  s_tdata;  wire s_tvalid, s_tready;
    wire [OUT_W-1:0] m_tdata;  wire m_tvalid, m_tready;
    wire [OUT_W*OUT_WORDS-1:0] result;
    wire result_valid, busy;

    finn_host_if #(.IN_W(IN_W), .IN_WORDS(IN_WORDS), .OUT_W(OUT_W), .OUT_WORDS(OUT_WORDS),
                   .CLK_MHZ(CLK_MHZ)) u_host (
        .clk(clk_acc), .rst(rst),
        .rx_valid(rx_valid), .rx_data(rx_data),
        .tx_start(tx_start), .tx_data(tx_data), .tx_busy(tx_busy),
        .s_axis_tdata(s_tdata), .s_axis_tvalid(s_tvalid), .s_axis_tready(s_tready),
        .m_axis_tdata(m_tdata), .m_axis_tvalid(m_tvalid), .m_axis_tready(m_tready),
        .result(result), .result_valid(result_valid), .busy(busy));

    finn_design_0 u_finn (
        .ap_clk(clk_acc), .ap_rst_n(~rst),
        .s_axis_0_tdata(s_tdata), .s_axis_0_tvalid(s_tvalid), .s_axis_0_tready(s_tready),
        .m_axis_0_tdata(m_tdata), .m_axis_0_tvalid(m_tvalid), .m_axis_0_tready(m_tready));

    // ---------------- display ----------------
    wire [3:0] cls; wire cls_valid;
    reg have = 1'b0;
    always @(posedge clk_acc) if (rst) have <= 1'b0; else if (cls_valid) have <= 1'b1;

    class_from_output #(.OUT_W(OUT_W), .OUT_WORDS(OUT_WORDS), .ELEM_W(OUT_ELEM_W),
                        .ELEMS_PER_WORD(OUT_ELEMS_PER_WORD), .SIGNED(OUT_SIGNED)) u_cls (
        .clk(clk_acc), .start(result_valid), .outv(result), .cls(cls), .valid(cls_valid));

    seg7_class #(.CLK_HZ(CLK_HZ)) u_seg (
        .clk(clk_acc), .cls(cls), .have(have), .seg(seven_seg), .digit(digit));

    lcd_class #(.CLK_HZ(CLK_HZ)) u_lcd (
        .clk(clk_acc), .rst(rst), .cls(cls), .have(have), .update(cls_valid),
        .lcd_rs(lcd_rs), .lcd_e(lcd_e), .lcd_data(lcd_data));

    reg [26:0] hb = 0;
    always @(posedge clk_acc) hb <= hb + 1'b1;
    wire [9:0] onehot = have ? (10'd1 << cls) : 10'd0;
    assign led = {hb[26], locked, busy, 3'b000, onehot};
endmodule
