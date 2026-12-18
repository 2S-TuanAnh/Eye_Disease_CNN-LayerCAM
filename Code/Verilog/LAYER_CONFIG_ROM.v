module LAYER_CONFIG_ROM (
    input  wire [2:0]  LAYER_INDEX,
    output reg  [6:0]  IN_SIZE,
    output reg  [2:0]  IN_SIZE_LOG2,
    output reg  [5:0]  IN_CHANNELS,
    output reg  [5:0]  OUT_SIZE,
    output reg  [2:0]  OUT_SIZE_LOG2,
    output reg  [5:0]  OUT_CHANNELS,
    output reg         POOL_ENABLE,
    output reg  [2:0]  GROUP_COUNT,
    output reg  [11:0] GROUP_BYTES,
    output reg  [15:0] LAYER_OFFSET,
    output reg         IS_FULLY_CONNECTED
);
    always @(*) begin
        IN_SIZE            = 7'd0;
        IN_SIZE_LOG2       = 3'd0;
        IN_CHANNELS        = 6'd0;
        OUT_SIZE           = 6'd0;
        OUT_SIZE_LOG2      = 3'd0;
        OUT_CHANNELS       = 6'd0;
        POOL_ENABLE        = 1'b0;
        GROUP_COUNT        = 3'd0;
        GROUP_BYTES        = 12'd0;
        LAYER_OFFSET       = 16'd0;
        IS_FULLY_CONNECTED = 1'b0;

        case (LAYER_INDEX)
            3'd0: begin
                IN_SIZE = 7'd64;  IN_SIZE_LOG2 = 3'd6;  IN_CHANNELS = 6'd3;
                OUT_SIZE = 6'd32; OUT_SIZE_LOG2 = 3'd5; OUT_CHANNELS = 6'd16;
                POOL_ENABLE = 1'b1; GROUP_COUNT = 3'd2;
                GROUP_BYTES = 12'd248; LAYER_OFFSET = 16'd1536;
            end
            3'd1: begin
                IN_SIZE = 7'd32;  IN_SIZE_LOG2 = 3'd5;  IN_CHANNELS = 6'd16;
                OUT_SIZE = 6'd16; OUT_SIZE_LOG2 = 3'd4; OUT_CHANNELS = 6'd24;
                POOL_ENABLE = 1'b1; GROUP_COUNT = 3'd3;
                GROUP_BYTES = 12'd1184; LAYER_OFFSET = 16'd2032;
            end
            3'd2: begin
                IN_SIZE = 7'd16;  IN_SIZE_LOG2 = 3'd4;  IN_CHANNELS = 6'd24;
                OUT_SIZE = 6'd8;  OUT_SIZE_LOG2 = 3'd3; OUT_CHANNELS = 6'd24;
                POOL_ENABLE = 1'b1; GROUP_COUNT = 3'd3;
                GROUP_BYTES = 12'd1760; LAYER_OFFSET = 16'd5584;
            end
            3'd3: begin
                IN_SIZE = 7'd8;   IN_SIZE_LOG2 = 3'd3;  IN_CHANNELS = 6'd24;
                OUT_SIZE = 6'd8;  OUT_SIZE_LOG2 = 3'd3; OUT_CHANNELS = 6'd32;
                POOL_ENABLE = 1'b0; GROUP_COUNT = 3'd4;
                GROUP_BYTES = 12'd1760; LAYER_OFFSET = 16'd10864;
            end
            3'd4: begin
                IN_SIZE = 7'd8;   IN_SIZE_LOG2 = 3'd3;  IN_CHANNELS = 6'd32;
                OUT_SIZE = 6'd8;  OUT_SIZE_LOG2 = 3'd3; OUT_CHANNELS = 6'd48;
                POOL_ENABLE = 1'b0; GROUP_COUNT = 3'd6;
                GROUP_BYTES = 12'd2336; LAYER_OFFSET = 16'd17904;
            end
            3'd5: begin
                IN_SIZE = 7'd1;   IN_SIZE_LOG2 = 3'd0;  IN_CHANNELS = 6'd48;
                OUT_SIZE = 6'd1;  OUT_SIZE_LOG2 = 3'd0; OUT_CHANNELS = 6'd8;
                POOL_ENABLE = 1'b0; GROUP_COUNT = 3'd1;
                GROUP_BYTES = 12'd416; LAYER_OFFSET = 16'd31920;
                IS_FULLY_CONNECTED = 1'b1;
            end
            3'd6: begin
                IN_SIZE = 7'd8;   IN_SIZE_LOG2 = 3'd3;  IN_CHANNELS = 6'd48;
                OUT_SIZE = 6'd8;  OUT_SIZE_LOG2 = 3'd3; OUT_CHANNELS = 6'd32;
                POOL_ENABLE = 1'b0; GROUP_COUNT = 3'd4;
                GROUP_BYTES = 12'd3488; LAYER_OFFSET = 16'd33024;
                IS_FULLY_CONNECTED = 1'b0;
            end
            3'd7: begin
                IN_SIZE = 7'd8;   IN_SIZE_LOG2 = 3'd3;  IN_CHANNELS = 6'd32;
                OUT_SIZE = 6'd8;  OUT_SIZE_LOG2 = 3'd3; OUT_CHANNELS = 6'd24;
                POOL_ENABLE = 1'b0; GROUP_COUNT = 3'd3;
                GROUP_BYTES = 12'd2336; LAYER_OFFSET = 16'd46976;
                IS_FULLY_CONNECTED = 1'b0;
            end
            default: ;
        endcase
    end
endmodule
