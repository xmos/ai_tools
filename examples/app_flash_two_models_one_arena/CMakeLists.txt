cmake_minimum_required(VERSION 3.21)
include($ENV{XMOS_CMAKE_PATH}/xcommon.cmake)
project(app_flash_two_models_one_arena)

if(NOT DEFINED APP_HW_TARGET)
  set(APP_HW_TARGET XK-EVK-XU316)
endif()

if(APP_HW_TARGET STREQUAL "XK-EVK-XU416")
  set(EXPORT_ARGS --vx4)
  set(CUSTOM_COMP_FLAGS -Wno-fptrgroup -lflash -lflashdata)
else()
  set(EXPORT_ARGS "")
  set(CUSTOM_COMP_FLAGS -report -mcmodel=large -Wno-xcore-fptrgroup -lquadflash)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/export.py" ${EXPORT_ARGS}
  WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
  COMMAND_ERROR_IS_FATAL ANY
)

set(XMOS_SANDBOX_DIR ${CMAKE_CURRENT_LIST_DIR}/../../..)
set(APP_XSCOPE_SRCS src/config.xscope)

set(APP_INCLUDES src)
set(APP_CXX_SRCS
  src/main.cpp
  src/model1.tflite.cpp
  src/model2.tflite.cpp
)

list(APPEND APP_COMPILER_FLAGS
  -O3
  -g
  -Wall
  -fxscope
  -DSHARED_TENSOR_ARENA
  ${CUSTOM_COMP_FLAGS}
)

set(APP_DEPENDENT_MODULES "ai_tools")
XMOS_REGISTER_APP()
