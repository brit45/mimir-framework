`timescale 1ns/1ps

module mimir_jtag_bridge_tb;
    reg sys_clk = 0;
    reg jtag_clk = 0;
    reg jtag_enable = 0;
    reg jtag_shift = 0;
    reg jtag_update = 0;
    reg jtag_reset_n = 0;
    reg jtag_tdi = 0;
    wire jtag_tdo;
    reg [7:0] response_data = 0;
    reg response_valid = 0;
    wire [7:0] request_data;
    wire request_valid;
    wire response_pop;
    wire jtag_active;
    reg saw_request = 0;
    reg saw_response_pop = 0;
    reg [7:0] observed_request_data = 0;
    integer index;
    integer attempts;

    always #5 sys_clk = ~sys_clk;
    always #25 jtag_clk = ~jtag_clk;
    always @(posedge sys_clk) begin
        if (request_valid) begin
            saw_request <= 1;
            observed_request_data <= request_data;
        end
        if (response_pop)
            saw_response_pop <= 1;
    end

    mimir_jtag_bridge dut (
        .sys_clk(sys_clk),
        .jtag_clk(jtag_clk),
        .jtag_enable(jtag_enable),
        .jtag_shift(jtag_shift),
        .jtag_update(jtag_update),
        .jtag_reset_n(jtag_reset_n),
        .jtag_tdi(jtag_tdi),
        .jtag_tdo(jtag_tdo),
        .response_data(response_data),
        .response_valid(response_valid),
        .request_data(request_data),
        .request_valid(request_valid),
        .response_pop(response_pop),
        .jtag_active(jtag_active)
    );

    task scan;
        input [31:0] host_word;
        output [31:0] device_word;
        begin
            @(negedge jtag_clk);
            jtag_enable = 1;
            jtag_shift = 0;
            jtag_update = 0;
            @(posedge jtag_clk);
            #1;
            device_word = 0;
            for (index = 0; index < 32; index = index + 1) begin
                @(negedge jtag_clk);
                jtag_shift = 1;
                jtag_tdi = host_word[index];
                device_word[index] = jtag_tdo;
                @(posedge jtag_clk);
            end
            @(negedge jtag_clk);
            jtag_shift = 0;
            jtag_update = 1;
            jtag_tdi = 0;
            @(posedge jtag_clk);
            #1;
            @(negedge jtag_clk);
            jtag_enable = 0;
            jtag_update = 0;
        end
    endtask

    reg [31:0] response;
    initial begin
        repeat (3) @(posedge sys_clk);
        jtag_reset_n = 1;

        scan(32'b0, response);
        if (response[31:16] != 16'h4d4a || !response[9])
            $fatal(1, "JTAG signature or initial request-ready flag is incorrect");

        scan(32'h0000_015a, response);
        wait (saw_request);
        if (observed_request_data != 8'h5a)
            $fatal(1, "JTAG request byte was not transferred");
        if (!jtag_active)
            $fatal(1, "JTAG transport did not become active");

        attempts = 0;
        while (!response[9] && attempts < 8) begin
            scan(32'b0, response);
            attempts = attempts + 1;
        end
        if (!response[9])
            $fatal(1, "JTAG request-ready did not recover after byte transfer");

        response_data = 8'ha5;
        response_valid = 1;
        attempts = 0;
        while (!response[8] && attempts < 8) begin
            scan(32'b0, response);
            attempts = attempts + 1;
        end
        if (!response[8] || response[7:0] != 8'ha5)
            $fatal(1, "JTAG response byte was not captured");

        scan(32'h0000_0200, response);
        wait (saw_response_pop);
        if (!response[8] || response[7:0] != 8'ha5)
            $fatal(1, "JTAG response acknowledgement lost the captured byte");

        $display("mimir_jtag_bridge_tb: PASS");
        $finish;
    end
endmodule
