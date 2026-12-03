#!/usr/bin/env python3
"""Generate LPF constraints from the shared iCESugar-Pro GPIO pin map."""
import argparse
from pathlib import Path
import re


PIN_PATTERN = re.compile(
    r'^MIMIR_FPGA_GPIO_PIN\("(?P<connector>P[2-6])", "(?P<site>[A-T][0-9]{1,2})"\)$'
)
EXPECTED_PIN_COUNT = 98


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--base-lpf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pins = []
    for line_number, line in enumerate(args.map.read_text().splitlines(), start=1):
        match = PIN_PATTERN.fullmatch(line)
        if not match:
            raise SystemExit(f"{args.map}:{line_number}: invalid GPIO map entry")
        pins.append((match["connector"], match["site"]))
    if len(pins) != EXPECTED_PIN_COUNT:
        raise SystemExit(f"expected {EXPECTED_PIN_COUNT} GPIO pins, found {len(pins)}")
    if len(set(pins)) != len(pins) or len({site for _, site in pins}) != len(pins):
        raise SystemExit("GPIO map contains duplicate connector aliases or FPGA sites")

    constraints = [args.base_lpf.read_text().rstrip(), ""]
    for index, (_, site) in enumerate(pins):
        constraints.extend(
            (
                f'LOCATE COMP "gpio[{index}]" SITE "{site}";',
                f'IOBUF PORT "gpio[{index}]" IO_TYPE=LVCMOS33 DRIVE=4;',
            )
        )
    args.output.write_text("\n".join(constraints) + "\n")


if __name__ == "__main__":
    main()
