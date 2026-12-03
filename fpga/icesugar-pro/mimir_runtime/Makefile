TARGET := mimir_runtime
GPIO_PIN_MAP := ../../../src/runtimes/fpga/FpgaGpioPinMap.def

.PHONY: all clean test-jtag

all: $(TARGET).bit

$(TARGET).lpf: icesugar_pro.lpf generate_gpio_pinmap.py $(GPIO_PIN_MAP)
	python3 generate_gpio_pinmap.py --map $(GPIO_PIN_MAP) \
		--base-lpf icesugar_pro.lpf --output $@

$(TARGET).json: top.v mimir_jtag_bridge.v
	yosys -p "read_verilog top.v mimir_jtag_bridge.v; synth_ecp5 -top top -json $@" top.v mimir_jtag_bridge.v

$(TARGET).config: $(TARGET).json $(TARGET).lpf
	nextpnr-ecp5 --25k --package CABGA256 --speed 6 \
		--json $(TARGET).json --lpf $(TARGET).lpf --textcfg $@ --freq 25

$(TARGET).bit: $(TARGET).config
	ecppack --svf $(TARGET).svf $< $@

test-jtag:
	iverilog -g2012 -s mimir_jtag_bridge_tb -o /tmp/mimir_jtag_bridge_tb \
		mimir_jtag_bridge.v mimir_jtag_bridge_tb.v
	vvp /tmp/mimir_jtag_bridge_tb
	rm -f /tmp/mimir_jtag_bridge_tb

clean:
	rm -f $(TARGET).json $(TARGET).config $(TARGET).bit $(TARGET).svf $(TARGET).lpf