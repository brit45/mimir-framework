module mimir_jtag_bridge (
    input wire sys_clk,
    input wire jtag_clk,
    input wire jtag_enable,
    input wire jtag_shift,
    input wire jtag_update,
    input wire jtag_reset_n,
    input wire jtag_tdi,
    output wire jtag_tdo,
    input wire [7:0] response_data,
    input wire response_valid,
    output reg [7:0] request_data = 0,
    output reg request_valid = 0,
    output reg response_pop = 0,
    output reg jtag_active = 0
);
    reg [31:0] shift_register = 0;
    reg [7:0] request_data_jtag = 0;
    reg request_toggle = 0;
    reg response_pop_toggle = 0;
    reg request_ack_toggle = 0;

    reg request_ack_meta = 0;
    reg request_ack_sync = 0;
    reg [7:0] response_data_meta = 0;
    reg [7:0] response_data_sync = 0;
    reg response_valid_meta = 0;
    reg response_valid_sync = 0;
    reg request_toggle_meta = 0;
    reg request_toggle_sync = 0;
    reg request_toggle_seen = 0;
    reg response_pop_toggle_meta = 0;
    reg response_pop_toggle_sync = 0;
    reg response_pop_toggle_seen = 0;

    reg captured_request_ready = 0;
    reg captured_response_valid = 0;

    assign jtag_tdo = shift_register[0];

    always @(posedge sys_clk) begin
        request_toggle_meta <= request_toggle;
        request_toggle_sync <= request_toggle_meta;
        response_pop_toggle_meta <= response_pop_toggle;
        response_pop_toggle_sync <= response_pop_toggle_meta;

        request_valid <= 0;
        response_pop <= 0;

        if (request_toggle_sync != request_toggle_seen) begin
            request_toggle_seen <= request_toggle_sync;
            request_data <= request_data_jtag;
            request_valid <= 1;
            request_ack_toggle <= request_toggle_sync;
        end

        if (response_pop_toggle_sync != response_pop_toggle_seen) begin
            response_pop_toggle_seen <= response_pop_toggle_sync;
            response_pop <= 1;
        end
    end

    always @(posedge jtag_clk or negedge jtag_reset_n) begin
        if (!jtag_reset_n) begin
            shift_register <= 0;
            request_data_jtag <= 0;
            request_toggle <= 0;
            response_pop_toggle <= 0;
            request_ack_meta <= 0;
            request_ack_sync <= 0;
            response_data_meta <= 0;
            response_data_sync <= 0;
            response_valid_meta <= 0;
            response_valid_sync <= 0;
            captured_request_ready <= 0;
            captured_response_valid <= 0;
            jtag_active <= 0;
        end else begin
            request_ack_meta <= request_ack_toggle;
            request_ack_sync <= request_ack_meta;
            response_data_meta <= response_data;
            response_data_sync <= response_data_meta;
            response_valid_meta <= response_valid;
            response_valid_sync <= response_valid_meta;

            if (jtag_enable) begin
                if (jtag_shift) begin
                    shift_register <= {jtag_tdi, shift_register[31:1]};
                end else if (!jtag_update) begin
                    captured_request_ready <= request_toggle == request_ack_sync;
                    captured_response_valid <= response_valid_sync;
                    shift_register <= {
                        16'h4d4a,
                        6'b000001,
                        request_toggle == request_ack_sync,
                        response_valid_sync,
                        response_data_sync
                    };
                end

                if (jtag_update) begin
                    jtag_active <= 1;
                    if (shift_register[8] && captured_request_ready) begin
                        request_data_jtag <= shift_register[7:0];
                        request_toggle <= ~request_toggle;
                    end
                    if (shift_register[9] && captured_response_valid) begin
                        response_pop_toggle <= ~response_pop_toggle;
                    end
                end
            end
        end
    end
endmodule
