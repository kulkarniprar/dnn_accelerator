// Simple 8N1 UART receiver / transmitter.
`timescale 1ns/1ps

module uart_rx #(
    parameter integer CLKS_PER_BIT = 50          // clk_hz / baud
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       rxd,
    output reg        valid,                      // 1-cycle pulse
    output reg  [7:0] data
);
    reg [2:0] sync = 3'b111;
    always @(posedge clk) sync <= {sync[1:0], rxd};
    wire rx = sync[2];

    localparam IDLE = 2'd0, START = 2'd1, BITS = 2'd2, STOP = 2'd3;
    reg [1:0]  st = IDLE;
    reg [15:0] cnt = 0;
    reg [2:0]  bitn = 0;
    reg [7:0]  sh = 0;

    always @(posedge clk) begin
        valid <= 1'b0;
        if (rst) begin
            st <= IDLE; cnt <= 0;
        end else case (st)
            IDLE:  if (!rx) begin st <= START; cnt <= 0; end
            START: if (cnt == CLKS_PER_BIT/2 - 1) begin
                       cnt <= 0;
                       if (!rx) begin st <= BITS; bitn <= 0; end else st <= IDLE;
                   end else cnt <= cnt + 1'b1;
            BITS:  if (cnt == CLKS_PER_BIT - 1) begin
                       cnt <= 0; sh <= {rx, sh[7:1]};
                       if (bitn == 3'd7) st <= STOP; else bitn <= bitn + 1'b1;
                   end else cnt <= cnt + 1'b1;
            STOP:  if (cnt == CLKS_PER_BIT - 1) begin
                       st <= IDLE; cnt <= 0;
                       if (rx) begin valid <= 1'b1; data <= sh; end   // drop framing errors
                   end else cnt <= cnt + 1'b1;
        endcase
    end
endmodule


module uart_tx #(
    parameter integer CLKS_PER_BIT = 50
)(
    input  wire       clk,
    input  wire       rst,
    input  wire       start,                      // pulse when !busy
    input  wire [7:0] data,
    output reg        txd = 1'b1,
    output wire       busy
);
    reg [3:0]  bitn = 0;
    reg [15:0] cnt = 0;
    reg [9:0]  sh = 10'h3FF;
    reg        act = 1'b0;
    assign busy = act;

    always @(posedge clk) begin
        if (rst) begin
            act <= 1'b0; txd <= 1'b1;
        end else if (!act) begin
            txd <= 1'b1;
            if (start) begin
                sh <= {1'b1, data, 1'b0}; act <= 1'b1; bitn <= 0; cnt <= 0;
            end
        end else begin
            txd <= sh[0];
            if (cnt == CLKS_PER_BIT - 1) begin
                cnt <= 0; sh <= {1'b1, sh[9:1]};
                if (bitn == 4'd9) act <= 1'b0; else bitn <= bitn + 1'b1;
            end else cnt <= cnt + 1'b1;
        end
    end
endmodule
