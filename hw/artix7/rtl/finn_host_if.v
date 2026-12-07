// Host interface between a byte stream (UART) and a FINN stitched IP.
//
// Protocol (PC -> FPGA, all multi-byte values little-endian):
//   'P'                      ping   -> 'K' IN_W[2] IN_WORDS[2] OUT_W[2] OUT_WORDS[2] CLK_MHZ[1] VER[1]
//   'I' <IN_WORDS*IN_W/8 B>  load image + run once
//                                    -> 'R' <OUT_BYTES result> <cycles[6]>
//   'B' N[2]                 replay the loaded image N times back to back
//                                    -> 'T' <cycles[6]> <mismatch[1]> <OUT_BYTES of image 1>
// cycles = accelerator clock cycles from the first input handshake to the last
// output handshake (latency for 'I', total time for N images for 'B').
// Image bytes are the folded NHWC stream; byte k of a word goes to bits [8k+7:8k].
`timescale 1ns/1ps

module finn_host_if #(
    parameter integer IN_W      = 24,
    parameter integer IN_WORDS  = 1024,
    parameter integer OUT_W     = 8,
    parameter integer OUT_WORDS = 1,
    parameter integer CLK_MHZ   = 100,
    parameter integer RX_TIMEOUT = 10_000_000       // cycles of silence that abort a load
)(
    input  wire                 clk,
    input  wire                 rst,
    // byte stream
    input  wire                 rx_valid,
    input  wire [7:0]           rx_data,
    output reg                  tx_start,
    output reg  [7:0]           tx_data,
    input  wire                 tx_busy,
    // FINN accelerator
    output wire [IN_W-1:0]      s_axis_tdata,
    output wire                 s_axis_tvalid,
    input  wire                 s_axis_tready,
    input  wire [OUT_W-1:0]     m_axis_tdata,
    input  wire                 m_axis_tvalid,
    output wire                 m_axis_tready,
    // status
    output reg  [OUT_W*OUT_WORDS-1:0] result,       // output words of the last single run
    output reg                  result_valid,       // pulse after an 'I' run
    output wire                 busy
);
    localparam integer IN_BYTES  = IN_W / 8;
    localparam integer OUT_BYTES = (OUT_W * OUT_WORDS) / 8;
    localparam integer AW = (IN_WORDS > 1) ? $clog2(IN_WORDS) : 1;
    localparam [7:0] VERSION = 8'd1;

    // ---------------- image buffer (simple dual port, BRAM) -----------------
    // LUT-RAM: keeps every block RAM for the accelerator (3072x8 costs ~400 LUTs)
    (* ram_style = "distributed" *) reg [IN_W-1:0] mem [0:IN_WORDS-1];
    reg              we = 1'b0;
    reg  [AW-1:0]    waddr = 0;
    reg  [IN_W-1:0]  wdata = 0;
    always @(posedge clk) if (we) mem[waddr] <= wdata;

    reg              run_reset = 1'b0;   // pulses before a run to rewind the read pointer
    reg  [AW-1:0]    rd_ptr = 0;
    wire             in_hs = s_axis_tvalid & s_axis_tready;
    wire [AW-1:0]    rd_ptr_inc = (rd_ptr == IN_WORDS - 1) ? {AW{1'b0}} : rd_ptr + 1'b1;
    wire [AW-1:0]    rd_next = in_hs ? rd_ptr_inc : rd_ptr;
    reg  [IN_W-1:0]  rd_data = 0;
    always @(posedge clk) begin
        rd_data <= mem[rd_next];         // rd_data always == mem[rd_ptr] -> full rate
        rd_ptr  <= run_reset ? {AW{1'b0}} : rd_next;
    end

    // ---------------- streaming engine ---------------------------------------
    reg        streaming = 1'b0;
    reg [15:0] n_imgs = 0;
    reg [15:0] in_imgs = 0, out_imgs = 0;
    reg [AW-1:0] in_word = 0;
    reg [15:0] out_word = 0;
    reg        counting = 1'b0;
    reg [47:0] cycles = 0;
    reg        mismatch = 1'b0;
    reg        run_done = 1'b0;
    reg [OUT_W*OUT_WORDS-1:0] first_out = 0;

    assign s_axis_tdata  = rd_data;
    assign s_axis_tvalid = streaming && (in_imgs < n_imgs) && !run_reset;
    assign m_axis_tready = 1'b1;
    wire   out_hs = m_axis_tvalid & m_axis_tready;

    always @(posedge clk) begin
        run_done <= 1'b0;
        if (rst || !streaming) begin
            in_imgs <= 0; out_imgs <= 0; in_word <= 0; out_word <= 0;
        end else begin
            if (in_hs) begin
                if (in_word == IN_WORDS - 1) begin in_word <= 0; in_imgs <= in_imgs + 1'b1; end
                else in_word <= in_word + 1'b1;
            end
            if (out_hs && out_imgs < n_imgs) begin
                if (out_imgs == 0)
                    first_out[out_word*OUT_W +: OUT_W] <= m_axis_tdata;
                else if (first_out[out_word*OUT_W +: OUT_W] != m_axis_tdata)
                    mismatch <= 1'b1;
                if (out_word == OUT_WORDS - 1) begin
                    out_word <= 0; out_imgs <= out_imgs + 1'b1;
                    if (out_imgs + 1'b1 == n_imgs) run_done <= 1'b1;
                end else out_word <= out_word + 1'b1;
            end
        end
        // cycle counter: first input handshake .. last output handshake (inclusive)
        if (rst) counting <= 1'b0;
        else if (streaming && in_hs && in_imgs == 0 && in_word == 0 && !counting) begin
            counting <= 1'b1; cycles <= 48'd1;
        end else if (counting) begin
            cycles <= cycles + 1'b1;
            if (out_hs && out_word == OUT_WORDS - 1 && out_imgs + 1'b1 == n_imgs) counting <= 1'b0;
        end
        if (rst || run_reset) mismatch <= 1'b0;
    end

    // ---------------- command FSM --------------------------------------------
    localparam S_IDLE = 4'd0, S_LOAD = 4'd1, S_NLO = 4'd2, S_NHI = 4'd3,
               S_PREP = 4'd4, S_RUN = 4'd5, S_REPLY = 4'd6, S_TXWAIT = 4'd7;
    localparam M_PING = 2'd0, M_RUN = 2'd1, M_BENCH = 2'd2;

    reg [3:0]  st = S_IDLE;
    reg [1:0]  mode = M_PING;
    reg [AW-1:0] lw = 0;                 // word being loaded
    reg [7:0]  lb = 0;                   // byte within word
    reg [IN_W-1:0] acc = 0;
    wire [IN_W+7:0] acc_cat = {rx_data, acc};
    wire [IN_W-1:0] acc_next = acc_cat[IN_W+7:8];   // valid for IN_W = 8, 16, 24, ...
    reg [31:0] silence = 0;
    reg [15:0] tx_idx = 0, tx_len = 0;
    reg [2:0]  prep = 0;

    assign busy = (st != S_IDLE);

    // reply byte mux
    reg [7:0] rbyte;
    always @* begin
        rbyte = 8'h00;
        case (mode)
        M_PING: case (tx_idx)
            0: rbyte = "K";
            1: rbyte = IN_W[7:0];      2: rbyte = IN_W[15:8];
            3: rbyte = IN_WORDS[7:0];  4: rbyte = IN_WORDS[15:8];
            5: rbyte = OUT_W[7:0];     6: rbyte = OUT_W[15:8];
            7: rbyte = OUT_WORDS[7:0]; 8: rbyte = OUT_WORDS[15:8];
            9: rbyte = CLK_MHZ[7:0];  10: rbyte = VERSION;
            default: rbyte = 8'h00;
        endcase
        M_RUN:
            if (tx_idx == 0) rbyte = "R";
            else if (tx_idx <= OUT_BYTES) rbyte = first_out[(tx_idx-1)*8 +: 8];
            else rbyte = cycles[(tx_idx-1-OUT_BYTES)*8 +: 8];
        M_BENCH:
            if (tx_idx == 0) rbyte = "T";
            else if (tx_idx <= 6) rbyte = cycles[(tx_idx-1)*8 +: 8];
            else if (tx_idx == 7) rbyte = {7'd0, mismatch};
            else rbyte = first_out[(tx_idx-8)*8 +: 8];
        default: rbyte = 8'h00;
        endcase
    end

    always @(posedge clk) begin
        we <= 1'b0; tx_start <= 1'b0; result_valid <= 1'b0; run_reset <= 1'b0;
        if (rst) begin
            st <= S_IDLE; streaming <= 1'b0;
        end else case (st)
        S_IDLE: begin
            streaming <= 1'b0;
            if (rx_valid) begin
                if (rx_data == "P") begin mode <= M_PING; tx_idx <= 0; tx_len <= 11; st <= S_REPLY; end
                else if (rx_data == "I") begin lw <= 0; lb <= 0; silence <= 0; st <= S_LOAD; end
                else if (rx_data == "B") begin silence <= 0; st <= S_NLO; end
            end
        end
        S_LOAD: begin
            if (rx_valid) begin
                silence <= 0;
                acc <= acc_next;                     // shift in from the top: first byte ends in LSBs
                if (lb == IN_BYTES - 1) begin
                    we <= 1'b1; waddr <= lw; wdata <= acc_next; lb <= 0;
                    if (lw == IN_WORDS - 1) begin
                        n_imgs <= 16'd1; mode <= M_RUN; prep <= 0; st <= S_PREP;
                    end else lw <= lw + 1'b1;
                end else lb <= lb + 1'b1;
            end else if (silence == RX_TIMEOUT) st <= S_IDLE;
            else silence <= silence + 1'b1;
        end
        S_NLO: if (rx_valid) begin n_imgs[7:0] <= rx_data; silence <= 0; st <= S_NHI; end
               else if (silence == RX_TIMEOUT) st <= S_IDLE; else silence <= silence + 1'b1;
        S_NHI: if (rx_valid) begin
                   n_imgs[15:8] <= rx_data;
                   mode <= M_BENCH; prep <= 0;
                   st <= ({rx_data, n_imgs[7:0]} == 16'd0) ? S_IDLE : S_PREP;
               end else if (silence == RX_TIMEOUT) st <= S_IDLE; else silence <= silence + 1'b1;
        S_PREP: begin                         // reset read pointer, let BRAM settle
            run_reset <= (prep < 3'd2);
            prep <= prep + 1'b1;
            if (prep == 3'd3) begin streaming <= 1'b1; st <= S_RUN; end
        end
        S_RUN: if (run_done) begin
            streaming <= 1'b0;
            tx_idx <= 0;
            tx_len <= (mode == M_RUN) ? (1 + OUT_BYTES + 6) : (8 + OUT_BYTES);
            if (mode == M_RUN) begin result_valid <= 1'b1; end
            st <= S_REPLY;
        end
        S_REPLY: if (!tx_busy) begin
            tx_data <= rbyte; tx_start <= 1'b1; st <= S_TXWAIT;
        end
        S_TXWAIT: if (tx_busy) begin           // transmitter accepted the byte
            if (tx_idx + 1'b1 == tx_len) st <= S_IDLE;
            else begin tx_idx <= tx_idx + 1'b1; st <= S_REPLY; end
        end
        default: st <= S_IDLE;
        endcase
    end

    always @(posedge clk) if (st == S_RUN && run_done && mode == M_RUN) result <= first_out;
endmodule
