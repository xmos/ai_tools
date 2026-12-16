xmos ai_tools change log
========================

1.5.0
----------

* CHANGED: replace VX4 target architecture name VX4A with VX4B.
* ADDED: VX4 (XK-EVK-XU416) flash support; flash examples build and run on XS3 and VX4.
* CHANGED: Unified flash API (``fast_flash_*``) across XS3 and VX4; XC callers pass ``&qspi`` to ``flash_server()``.
* ADDED: Model input/output dims check in device simulation tests.
* CHANGED: lib_tflite_micro runtime is installed with ``cmake --install`` instead of a release zip.
* CHANGED: XNNPACK disabled in the device simulation reference interpreter.
* FIXED: Python package README.
* ADDED: Transpose optimizations; redundant double transposes are erased and transposes move over slice ops.
* FIXED: Incorrect reshape parameter when fully connected input is 3D or above.

1.4.5
-----

* FIXED: Improved bias and float conversion in Output Transformation for more accurate results.
* ADDED: Export checks in tests if operations are unoptimised, preventing invalid exports.

1.4.4
-----

* ADDED: Added batched matrix multiplication support.
* ADDED: Integration simulation testing of vx4 and xs3 against reference.
* FIXED: Layer ``mat_mul_generic_binary`` on vx4 platform.

1.4.3.dev50
-----------

  * CHANGED: Size optimization is now enabled by default for VX4 runtime builds; ENABLE_SIZE_OPT is no longer required.
  * CHANGED: Linux CI builds run natively; the root Docker build image is removed.
  * CHANGED: Linux wheels now require glibc 2.31 or later, using the manylinux_2_31_x86_64 platform tag.
  * CHANGED: lib_nn built as a static library and linked accordingly.
  * CHANGED: Additional lib_nn improvements for elementwise operations, lookup, quantization and matrix multiplication, grouped as dependency improvements.
  * CHANGED: Updated examples to use the xcommon cmake build system.
  * REMOVED: The app_flash_4 and app_no_flash_with_ioserver examples.

1.4.3.dev40
-----------

  * ADDED: CMake option (`ENABLE_SIZE_OPT`) to optimize `libtflitemicro.a` size on Vx4.
  
1.4.3.dev39
-----------

  * ADDED: xcommon_cmake support
  * CHANGED: Replaced xmake with xcommon cmake for building the mobilenetv2 application.

1.4.3.dev37
-----------

  * FIXED: mul_elementwise and add_elementwise for vx4b platform (reference fallback for now).  

1.4.3.dev33
-----------

  * FIXED: stack-size warnings for vx4b platform.
