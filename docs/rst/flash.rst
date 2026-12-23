Using flash memory
==================

In order to use flash memory with AI tools, your main program needs to be
slightly more complex. We discuss a sequence of options, starting with the
simplest one comprising a single network on a single physical core, and the
final one being a multi-core, multi-network one.

Introduction
------------

XMOS devices enable you to use any type of flash device, as the device
drivers are programmed in software. AI-tools is shipped with a
high-performance flash driver for Quad-flash (also known as QPI or QSPI).
This fast driver measures, at start-up time, the latencies of the
particular flash device and particular XMOS device (due to process
variations and the input voltages on the particular board), and picks a
safe timing window to run the device at high speed; up to 133 MHz, 66
MByte/s.


For each application program
----------------------------

#. Create a directory ``my_models/app_model_flash_single_core`` inside your
   clone of the ``ai_tools`` repository. The build below finds the
   ``ai_tools`` CMake module relative to this location, so keep it two
   levels below the repository root.
 
#. Copy your ``source_model.tflite`` file to this directory
 
#. Run the graph-transformer::
 
     xcore-opt source_model.tflite -o model.tflite --xcore-weights-file model.params
 
   This creates four files:
   
   * ``model.tflite`` - optimized tflite model file
 
   * ``model.tflite.cpp`` - optimized C++ model file
 
   * ``model.tflite.h`` - C++ header file which provides API
 
   * ``model.params`` - A file containing all parameters for this model
 
   The parameter file has to be made into a flash image (a file that can be
   written to flash), for this use the ``generate_flash()`` function via the
   Python interface.
 
   .. code-block:: Python
 
     from xmos_ai_tools import xformer as xf
     xf.generate_flash(
         output_file="xcore_flash_binary.out",
         model_files=["model.tflite"],
         param_files=["model.params"]
     )
 
   The flash image .out file can be flashed on XCORE.AI using ``xflash``::
 
     xflash --data xcore_flash_binary.out --target XCORE-AI-EXPLORER
 
   Replace the target with the board that you use.
 
#. Create a src directory and copy ``image.h`` and ``image2.h`` from
   ``examples/app_flash_single_model/src`` into it. These hold the sample
   input images that ``main.cpp`` feeds to the model; they are sized for a
   96x96x3 input, so replace them with your own data if your model's input
   differs. Then create ``main.cpp`` there with the following contents:

   .. literalinclude:: ../../examples/app_flash_single_model/src/main.cpp
 
#. Move the output files ``model.tflite.cpp`` and ``model.tflite.h`` into
   the src directory.
 
#. Create a ``CMakeLists.txt`` in ``app_model_flash_single_core`` with the
   following lines:
 
   .. code-block:: cmake

     cmake_minimum_required(VERSION 3.21)
     include($ENV{XMOS_CMAKE_PATH}/xcommon.cmake)
     project(app_model_flash_single_core)

     set(APP_HW_TARGET XK-EVK-XU316)
     set(XMOS_SANDBOX_DIR ${CMAKE_CURRENT_LIST_DIR}/../../..)
     set(APP_XSCOPE_SRCS src/config.xscope)

     set(APP_INCLUDES src)
     set(APP_CXX_SRCS
       src/main.cpp
       src/model.tflite.cpp
     )

     list(APPEND APP_COMPILER_FLAGS
       -O3
       -g
       -Wall
       -fxscope
       -report
       -mcmodel=large
       -Wno-xcore-fptrgroup
       -lquadflash
     )

     set(APP_DEPENDENT_MODULES "ai_tools")
     XMOS_REGISTER_APP()

   This builds for XS3 (XK-EVK-XU316). For VX4 (XK-EVK-XU416), see
   ``examples/app_flash_single_model/CMakeLists.txt`` for the target and
   compiler flags to use, and pass ``--xcore-target-arch=VX4B`` to
   ``xcore-opt``.
 
#. Create a file ``config.xscope`` in the src directory with the following lines:
 
   .. literalinclude:: ../../examples/app_flash_single_model/src/config.xscope
      :language: xml
 
#. Source the tools according to your platform (Windows: double click the
   tools icon; Mac: ``source /Applications/XMOS_XTC_<PATH>/Setenv`` Linux:
   ``pushd <PATH-TO-TOOLS>; source SetEnv; popd``)
 
#. Configure and build::
 
     cmake -G "Unix Makefiles" -B build
     xmake -C build
 
#. Plug an explorer board into your computer and run::
 
     xrun --xscope bin/app_model_flash_single_core.xe
 
#. This should run the network

Programs with more than one model
---------------------------------

If you have multiple Neural Networks, each of which wants to use flash,
create a new directory ``my_models/app_model_flash_two_models`` next to the
single-model one, copy both source models into it, and transform each in
turn. Give each model its own naming prefix, so that their generated C++
functions (``model1_init()``, ``model2_init()``, ...) do not clash::

    xcore-opt source_model1.tflite -o model1.tflite --xcore-weights-file model1.params --xcore-naming-prefix model1_
    xcore-opt source_model2.tflite -o model2.tflite --xcore-weights-file model2.params --xcore-naming-prefix model2_

This creates eight files

   * ``model1.tflite`` - optimized tflite model file for model 1
   * ``model1.tflite.cpp`` - optimized C++ model file for model 1
   * ``model1.tflite.h`` - C++ header file which provides API for model 1
   * ``model1.params`` - A file containing all parameters for model 1
   * ``model2.tflite`` - optimized tflite model file for model 2
   * ``model2.tflite.cpp`` - optimized C++ model file for model 2
   * ``model2.tflite.h`` - C++ header file which provides API for model 2
   * ``model2.params`` - A file containing all parameters for model 2

The parameter files have to be assembled together into a single flash image
(the file that can be written to flash), for this use the
``generate_flash()`` function via the Python interface.

  .. code-block:: Python

    from xmos_ai_tools import xformer as xf
    xf.generate_flash(
        output_file="xcore_flash_binary.out",
        model_files=["model1.tflite", "model2.tflite"],
        param_files=["model1.params", "model2.params"]
    )

We need a slightly different main.cpp:

  .. literalinclude:: ../../examples/app_flash_two_models/src/main.cpp

* Move the output files ``model1.tflite.cpp``, ``model1.tflite.h``,
  ``model2.tflite.cpp`` and ``model2.tflite.h`` into the src directory.

* Copy ``image.h`` and ``image2.h`` from ``examples/app_flash_two_models/src``
  into the src directory; ``main.cpp`` includes them as sample inputs.

* Create ``config.xscope`` in the src directory, as for a single model.

* Create a ``CMakeLists.txt`` like the single-model one, with a new project
  name and both generated model sources:

  .. code-block:: cmake

    project(app_model_flash_two_models)
    # ... other lines as for a single model ...
    set(APP_CXX_SRCS
      src/main.cpp
      src/model1.tflite.cpp
      src/model2.tflite.cpp
    )

* Build the binary, write the flash image and run it::

    cmake -G "Unix Makefiles" -B build
    xmake -C build
    xflash --data xcore_flash_binary.out --target XCORE-AI-EXPLORER
    xrun --xscope bin/app_model_flash_two_models.xe
