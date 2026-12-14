# Copyright 2026 XMOS LIMITED.
# This Software is subject to the terms of the XMOS Public Licence: Version 1.

import argparse
from pathlib import Path

from xmos_ai_tools import xformer as xf


cwd = Path(__file__).parent
model_in = cwd / "vww_quant.tflite"
model_out = cwd / "src/model.tflite"
params_file = cwd / "model.params"
flash_out = cwd / "xcore_flash_binary.out"


def _parse_args():
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Export model and flash image")
    parser.add_argument("--vx4", action="store_true", help="target VX4A (default XS3A)")
    return parser.parse_args()


def _convert_params(vx4):
    """xformer options: external weights file, plus target arch for vx4."""
    params = [("xcore-weights-file", params_file)]
    if vx4:
        params.append(("xcore-target-arch", "VX4A"))
    return params


def export(vx4=False):
    """Convert the tflite model with xformer, weights going to the params file."""
    assert model_in.exists(), f"Model not found: {model_in}"
    xf.convert(model_in, model_out, _convert_params(vx4))


def generate_flash():
    """Pack the converted model and its params into a flash image."""
    xf.generate_flash(
        output_file=flash_out,
        model_files=[model_out],
        param_files=[params_file],
    )


def main():
    args = _parse_args()
    export(vx4=args.vx4)
    generate_flash()


if __name__ == "__main__":
    main()
