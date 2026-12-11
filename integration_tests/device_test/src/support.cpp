#include <stdint.h>
#include <stdio.h>
#include "model.tflite.h"
#include "test_utils.h"

extern "C" {
void run(unsigned io_channel) {
  model_init(NULL);
  size_t num_inputs = model_inputs();
  size_t num_outputs = model_outputs();

  num_inputs = 1; // the logic before, only process single input
  num_outputs = 1; // the logic before, only process single output

  // check the inputs dims
  for (size_t i = 0; i < num_inputs; i++) {
      int8_t *inputs = (int8_t *)model_input_ptr(i);
      unsigned input_size = model_input_size(i);

      TfLiteTensor *input_tsr = model_input(i);
      check_dims(input_tsr, input_size);
  }

  // check the outputs dims
  for (size_t i = 0; i < num_outputs; i++) {
      TfLiteTensor *output_tsr = model_output(i);
      unsigned output_size = model_output_size(i);

      check_dims(output_tsr, output_size);
  }

  model_ioserver(io_channel);
}
}

