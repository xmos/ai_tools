#include <stdint.h>
#include <stdio.h>
#include "model.tflite.h"
#include "test_utils.h"

extern "C" {
void run(unsigned io_channel) {
  model_init(NULL);
  
  // check the inputs dims
  inputs_dim_check();

  // check the outputs dims
  outputs_dim_check();

  model_ioserver(io_channel);
}
}
