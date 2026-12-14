# Copyright 2026 XMOS LIMITED.
# This Software is subject to the terms of the XMOS Public Licence: Version 1.

import argparse
from pathlib import Path

from xmos_ai_tools import xformer as xf


cwd = Path(__file__).parent
models = ["model1", "model2"]
flash_out = cwd / "xcore_flash_binary.out"


def _parse_args():
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Export two models and one flash image")
    parser.add_argument("--vx4", action="store_true", help="target VX4A (default XS3A)")
    return parser.parse_args()


def _model_out(name):
    """Converted model path for a model name."""
    return cwd / f"src/{name}.tflite"


def _params_file(name):
    """Flash params path for a model name."""
    return cwd / f"{name}.params"


def _convert_params(name, vx4):
    """xformer options: params file and naming prefix per model, plus target arch for vx4."""
    params = [
        ("xcore-weights-file", _params_file(name)),
        ("xcore-naming-prefix", f"{name}_"),
    ]
    if vx4:
        params.append(("xcore-target-arch", "VX4A"))
    return params


def export(vx4=False):
    """Convert vww_quant1/2.tflite with xformer, weights going to model1/2.params."""
    for i, name in enumerate(models, start=1):
        model_in = cwd / f"vww_quant{i}.tflite"
        assert model_in.exists(), f"Model not found: {model_in}"
        xf.convert(model_in, _model_out(name), _convert_params(name, vx4))


def generate_flash():
    """Pack both converted models and their params into one flash image."""
    xf.generate_flash(
        output_file=flash_out,
        model_files=[_model_out(name) for name in models],
        param_files=[_params_file(name) for name in models],
    )


def main():
    args = _parse_args()
    export(vx4=args.vx4)
    generate_flash()


if __name__ == "__main__":
    main()
