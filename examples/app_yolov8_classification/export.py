import argparse
import os
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import numpy as np
from ultralytics import YOLO
from xmos_ai_tools import xformer
from xmos_ai_tools.xinterpreters import TFLMHostInterpreter

IMG_SIZE = 160
THREAD_COUNT = 5
cwd = Path(__file__).parent
model_out = cwd / "src/model.tflite"
params_file = cwd / "src/model_flash.params"
flash_out = cwd / "xcore_flash_binary.out"
sample_image = cwd / "lion.bin"  # 160x160x3 uint8, ImageNet class 291


def _parse_args():
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Export YOLOv8 classification model and flash image")
    parser.add_argument("--vx4", action="store_true", help="target VX4A (default XS3A)")
    return parser.parse_args()


def _export_int8_tflite():
    """Export yolov8n-cls to a full-int8 TFLite model with Ultralytics."""
    model = YOLO("yolov8n-cls.pt")
    saved_model_dir = Path(model.export(format="tflite", imgsz=IMG_SIZE, int8=True, device="cpu")).parent
    return saved_model_dir / "yolov8n-cls_full_integer_quant.tflite"


def _convert_params(vx4):
    """xformer options: params to flash, THREAD_COUNT threads, model_ prefix, plus target arch for vx4."""
    params = [
        ("xcore-weights-file", params_file),
        ("xcore-thread-count", THREAD_COUNT),
        ("xcore-naming-prefix", "model_"),
    ]
    if vx4:
        params.append(("xcore-target-arch", "VX4A"))
    return params


def export(vx4=False):
    """Export the int8 model, then optimise it for xcore with xformer."""
    tflite_model = _export_int8_tflite()
    assert tflite_model.exists(), f"Model not found: {tflite_model}"
    xformer.convert(tflite_model, model_out, _convert_params(vx4))


def generate_flash():
    """Pack the converted model and its params into a flash image."""
    xformer.generate_flash(
        output_file=flash_out,
        model_files=[model_out],
        param_files=[params_file],
    )


def check_on_host():
    """Run the sample lion image on the host interpreter and print the class."""
    image = (np.fromfile(sample_image, dtype=np.uint8).astype(np.int16) - 128).astype(np.int8)
    interpreter = TFLMHostInterpreter()
    interpreter.set_model(model_path=model_out, params_path=params_file)
    interpreter.allocate_tensors()
    (input_details,) = interpreter.get_input_details()
    (output_details,) = interpreter.get_output_details()
    interpreter.set_tensor(input_details["index"], image.reshape(input_details["shape"]))
    interpreter.invoke()
    print(f"Inferred imagenet class = {interpreter.get_tensor(output_details['index']).argmax()}")


def main():
    args = _parse_args()
    export(vx4=args.vx4)
    generate_flash()
    check_on_host()


if __name__ == "__main__":
    main()
