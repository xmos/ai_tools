#include <stdint.h>
#include <stdio.h>
#include "model.tflite.h"
#include "test_utils.h"

extern "C" {
void run(unsigned io_channel) {
  model_init(NULL);
  unsigned input_size = model_input_size(0);
  unsigned output_size = model_output_size(0);
  TfLiteTensor *input = model_input(0);
  TfLiteTensor *output = model_output(0);
  int input_dims_len = model_input_dims_len(0);
  int output_dims_len = model_output_dims_len(0);
  int *input_dims = model_input_dims(0);
  int *output_dims = model_output_dims(0);

  check_dims(input, input_dims_len, input_dims, input_size);
  check_dims(output, output_dims_len, output_dims, output_size);

  model_ioserver(io_channel);
}
}

