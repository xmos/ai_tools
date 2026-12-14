YOLOv8 example with flash
=========================

Please consult `here <../../docs/rst/flow.rst>`_ on how to install the tools.

Setup
-----

Install the Python dependencies for this example after installing
``xmos-ai-tools``::

  python -m pip install -r requirements.txt

The requirements file includes additional version bounds for the Python export
path used by this example, including a Python 3.11-compatible ``onnx2tf``
version. Run the requirements install after installing ``xmos-ai-tools`` so
these bounds override any incompatible transitive packages selected by the base
tools installation.

The model generation script disables Ultralytics package auto-installation to
avoid changing dependencies at runtime. If a previous run upgraded ``protobuf``
or installed a different ``onnx2tf`` version, rerun
``python -m pip install -r requirements.txt`` before generating the model.

Build and run
-------------

Configuring the build runs ``export.py``, which generates the model sources and
the flash image (with ``--vx4`` when ``APP_HW_TARGET=XK-EVK-XU416``). Then build
the application, flash the model data, and run it::

  # For XS3 (XCORE.AI)
  cmake -G "Unix Makefiles" -B build_xs3
  xmake -C build_xs3
  xflash --target XK-EVK-XU316 --data xcore_flash_binary.out
  # For VX4 (XCORE-400)
  cmake -G "Unix Makefiles" -B build_vx4 -DAPP_HW_TARGET=XK-EVK-XU416
  xmake -C build_vx4
  xflash --target XK-EVK-XU416 --data xcore_flash_binary.out

  xrun --xscope bin/app_yolov8_classification.xe

Generated files
---------------

The model generation step downloads or creates these files::

  yolov8n-cls.pt
  yolov8n-cls.onnx
  yolov8n-cls_saved_model/
  src/model.tflite
  src/model.tflite.cpp
  src/model.tflite.h
  src/model_flash.params
  xcore_flash_binary.out

The ``src/model.tflite.cpp`` and ``src/model.tflite.h`` files are generated
source files used by the CMake build. The ``src/model_flash.params`` and
``xcore_flash_binary.out`` files contain the model weights for flash.

Ultralytics exports the full-int8 TFLite model
(``yolov8n-cls_saved_model/yolov8n-cls_full_integer_quant.tflite``), which
``xcore-opt`` then optimises for xcore. The script finishes by running the lion
image on the host interpreter and printing the inferred class.

Output
------

In the example, we inference the model with a sample image of a LION. 
Running the example should print::

  Inferred class = 291 (score ...)
  Correct - Inferred class is LION!

The same lion image is saved in raw format as ``lion.bin`` for inference on the
host interpreter, and as a header file in ``src/lion.h`` for inference on device.
