// Behavioural stand-in for the FINN stitched IP (simulation only).
// Class = (sum of all input bytes of an image) mod 10, emitted LAT cycles after
// the last input word.  Input backpressure: tready low 1 cycle out of 4
// (initiation interval = 4/3 cycles per word).  Output: index (OUT_WORDS=1) or
// OUT_WORDS signed logits with the winning class = 100, others = -5.
`timescale 1ns/1ps
module finn_design_0 #(
    parameter integer IN_W = 24, OUT_W = 8, OUT_WORDS = 1,
    parameter integer IN_WORDS = 16, LAT = 37
)(
    input  wire ap_clk, input wire ap_rst_n,
    input  wire [IN_W-1:0] s_axis_0_tdata, input wire s_axis_0_tvalid, output wire s_axis_0_tready,
    output reg  [OUT_W-1:0] m_axis_0_tdata, output reg m_axis_0_tvalid, input wire m_axis_0_tready
);
    reg [1:0] ph = 0;
    always @(posedge ap_clk) ph <= ph + 1'b1;
    assign s_axis_0_tready = ap_rst_n && (ph != 2'd3);

    integer sum = 0, words = 0, b;
    // result queue with ready-times
    integer q_cls [0:63]; integer q_t [0:63]; integer qh = 0, qt = 0; integer now = 0, ow = 0;
    always @(posedge ap_clk) begin
        now = now + 1;
        if (!ap_rst_n) begin sum = 0; words = 0; m_axis_0_tvalid <= 0; end
        else begin
            if (s_axis_0_tvalid && s_axis_0_tready) begin
                for (b = 0; b < IN_W/8; b = b + 1) sum = sum + ((s_axis_0_tdata >> (8*b)) & 8'hFF);
                words = words + 1;
                if (words == IN_WORDS) begin
                    q_cls[qt % 64] = sum % 10; q_t[qt % 64] = now + LAT; qt = qt + 1; sum = 0; words = 0;
                end
            end
            if (m_axis_0_tvalid && m_axis_0_tready) begin
                m_axis_0_tvalid <= 0;
                ow = ow + 1;
                if (ow == OUT_WORDS) begin ow = 0; qh = qh + 1; end
            end
            if ((!m_axis_0_tvalid || m_axis_0_tready) && qh < qt && q_t[qh % 64] <= now &&
                !(m_axis_0_tvalid && m_axis_0_tready && ow == 0 && qh >= qt)) begin
                if (qh < qt) begin
                    m_axis_0_tvalid <= 1;
                    if (OUT_WORDS == 1) m_axis_0_tdata <= q_cls[qh % 64];
                    else m_axis_0_tdata <= (ow == q_cls[qh % 64]) ? 16'sd100 : -16'sd5;
                end
            end
        end
    end
endmodule
