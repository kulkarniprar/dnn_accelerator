// Pin-level testbench: UART bytes in/out of top_artix7 with a mock FINN core.
// Run:  iverilog -g2012 -DSIM -o tb sim/tb_top.v sim/mock_finn.v rtl/*.v && vvp tb
`timescale 1ns/1ps

module tb;
    parameter integer IN_W = 24, IN_WORDS = 16;
`ifdef LOGITS
    parameter integer OUT_W = 16, OUT_WORDS = 10, ELEM_W = 16, EPW = 1, SGN = 1;
`else
    parameter integer OUT_W = 8, OUT_WORDS = 1, ELEM_W = 8, EPW = 1, SGN = 0;
`endif
    localparam integer BAUD = 10_000_000, CPB = 10;       // 100 MHz / 10 Mbaud
    localparam integer IN_BYTES = IN_W / 8 * IN_WORDS, OUT_BYTES = OUT_W * OUT_WORDS / 8;

    reg clk = 0; always #5 clk = ~clk;
    reg rxd = 1; wire txd;
    reg pb = 0;
    wire [15:0] led; wire [7:0] seg; wire [3:0] dig; wire rs, e; wire [7:0] ld;

    top_artix7 #(.IN_W(IN_W), .IN_WORDS(IN_WORDS), .OUT_W(OUT_W), .OUT_WORDS(OUT_WORDS),
                 .OUT_ELEM_W(ELEM_W), .OUT_ELEMS_PER_WORD(EPW), .OUT_SIGNED(SGN),
                 .CLK_MHZ(100), .BAUD(BAUD)) dut (
        .clk(clk), .pb_reset(pb), .usb_uart_rxd(rxd), .usb_uart_txd(txd),
        .led(led), .seven_seg(seg), .digit(dig), .lcd_rs(rs), .lcd_e(e), .lcd_data(ld));

    defparam dut.u_host.RX_TIMEOUT = 1000;
    defparam dut.u_finn.IN_W = IN_W;
    defparam dut.u_finn.IN_WORDS = IN_WORDS;
    defparam dut.u_finn.OUT_W = OUT_W;
    defparam dut.u_finn.OUT_WORDS = OUT_WORDS;

    task send_byte(input [7:0] b); integer i; begin
        rxd = 0; repeat (CPB) @(posedge clk);
        for (i = 0; i < 8; i = i + 1) begin rxd = b[i]; repeat (CPB) @(posedge clk); end
        rxd = 1; repeat (CPB) @(posedge clk);
    end endtask

    // capture bytes from txd
    reg [7:0] rxbuf [0:255]; integer nrx = 0;
    initial begin : cap
        integer i; reg [7:0] b;
        forever begin
            @(negedge txd);
            repeat (CPB/2) @(posedge clk);
            for (i = 0; i < 8; i = i + 1) begin repeat (CPB) @(posedge clk); b[i] = txd; end
            repeat (CPB) @(posedge clk);
            rxbuf[nrx] = b; nrx = nrx + 1;
        end
    end
    task wait_bytes(input integer n); integer t; begin
        t = 0;
        while (nrx < n && t < 2_000_000) begin @(posedge clk); t = t + 1; end
        if (nrx < n) begin $display("FAIL: timeout waiting for %0d bytes (got %0d)", n, nrx); $finish; end
    end endtask
    function [47:0] le48(input integer off); integer i; begin
        le48 = 0; for (i = 0; i < 6; i = i + 1) le48 = le48 | (rxbuf[off+i] << (8*i));
    end endfunction

    reg [7:0] img [0:IN_BYTES-1];
    integer errors = 0;
    integer k, s, expect_cls, got_cls;
    reg [47:0] lat, tot;

    task check_class(input integer off); integer j, best; reg signed [15:0] v, bv; begin
        if (OUT_WORDS == 1) got_cls = rxbuf[off];
        else begin
            best = 0; bv = {rxbuf[off+1], rxbuf[off]};
            for (j = 1; j < OUT_WORDS; j = j + 1) begin
                v = {rxbuf[off+2*j+1], rxbuf[off+2*j]};
                if (v > bv) begin bv = v; best = j; end
            end
            got_cls = best;
        end
    end endtask

    initial begin
        repeat (400) @(posedge clk);
        // ---- ping
        send_byte("P"); wait_bytes(11);
        if (rxbuf[0] != "K" || {rxbuf[2], rxbuf[1]} != IN_W || {rxbuf[4], rxbuf[3]} != IN_WORDS ||
            {rxbuf[6], rxbuf[5]} != OUT_W || {rxbuf[8], rxbuf[7]} != OUT_WORDS || rxbuf[9] != 100)
            begin $display("FAIL ping"); errors = errors + 1; end
        else $display("ok   ping: IN_W=%0d IN_WORDS=%0d OUT_W=%0d OUT_WORDS=%0d clk=%0d ver=%0d",
                      IN_W, IN_WORDS, OUT_W, OUT_WORDS, rxbuf[9], rxbuf[10]);

        // ---- three different images, single run
        for (s = 0; s < 3; s = s + 1) begin
            nrx = 0; expect_cls = 0;
            for (k = 0; k < IN_BYTES; k = k + 1) begin img[k] = (k * 7 + s * 13 + 1) & 8'hFF; expect_cls = expect_cls + img[k]; end
            expect_cls = expect_cls % 10;
            send_byte("I");
            for (k = 0; k < IN_BYTES; k = k + 1) send_byte(img[k]);
            wait_bytes(1 + OUT_BYTES + 6);
            check_class(1);
            lat = le48(1 + OUT_BYTES);
            if (rxbuf[0] != "R" || got_cls != expect_cls) begin
                $display("FAIL run %0d: hdr=%c class=%0d expected=%0d", s, rxbuf[0], got_cls, expect_cls); errors = errors + 1;
            end else $display("ok   run %0d: class=%0d latency=%0d cycles", s, got_cls, lat);
            repeat (50) @(posedge clk);
            if (dut.have !== 1'b1 || dut.cls != expect_cls) begin
                $display("FAIL display class %0d", dut.cls); errors = errors + 1;
            end
        end

        // ---- bench N=20 on the last image
        nrx = 0;
        send_byte("B"); send_byte(8'd20); send_byte(8'd0);
        wait_bytes(8 + OUT_BYTES);
        tot = le48(1);
        check_class(8);
        if (rxbuf[0] != "T" || rxbuf[7] != 0 || got_cls != expect_cls || tot <= lat) begin
            $display("FAIL bench: hdr=%c mismatch=%0d class=%0d total=%0d", rxbuf[0], rxbuf[7], got_cls, tot);
            errors = errors + 1;
        end else
            $display("ok   bench: 20 images in %0d cycles -> %0d cycles/image (mock II = %0d), mismatch=%0d",
                     tot, tot / 20, IN_WORDS * 4 / 3, rxbuf[7]);

        // ---- garbage + timeout recovery, then ping again
        nrx = 0;
        send_byte("I"); send_byte(8'h01);                       // truncated image
        repeat (1100) @(posedge clk);                            // > RX_TIMEOUT override (1000)
        send_byte("P"); wait_bytes(11);
        if (rxbuf[0] != "K") begin $display("FAIL recovery"); errors = errors + 1; end
        else $display("ok   recovery after truncated image");

        if (errors == 0) $display("ALL TESTS PASSED"); else $display("%0d ERRORS", errors);
        $finish;
    end
endmodule
