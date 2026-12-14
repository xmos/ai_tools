# Copyright 2026 XMOS LIMITED.
# This Software is subject to the terms of the XMOS Public Licence: Version 1.

import argparse
from pathlib import Path

from xmos_ai_tools import xformer as xf


cwd = Path(__file__).parent
model_in = cwd / "vww_quant.tflite"
model_out = cwd / "src/model.tflite"


def _parse_args():
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Export model with weights in the binary")
    parser.add_argument("--vx4", action="store_true", help="target VX4A (default XS3A)")
    return parser.parse_args()


def _convert_params(vx4):
    """xformer options: none for XS3, target arch for vx4."""
    return [("xcore-target-arch", "VX4A")] if vx4 else []


def export(vx4=False):
    """Convert the tflite model with xformer, weights kept in the generated sources."""
    assert model_in.exists(), f"Model not found: {model_in}"
    xf.convert(model_in, model_out, _convert_params(vx4))


def main():
    args = _parse_args()
    export(vx4=args.vx4)


if __name__ == "__main__":
    main()
