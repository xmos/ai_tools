#include <stdio.h>
#include <assert.h>

#include "model.tflite.h"
#include "test_utils.h"

int main(int argc, char *argv[])
{
    model_init(NULL);

    // check the inputs dims
    inputs_dim_check();

    // check the outputs dims
    outputs_dim_check();

    // check args
    size_t num_inputs = model_inputs();
    size_t num_outputs = model_outputs();
    assert((size_t)argc == 1 + num_inputs + num_outputs);
    char **input_files = argv + 1;
    char **output_files = argv + 1 + num_inputs;

    // read inputs
    for (size_t i = 0; i < num_inputs; i++) {
        int8_t *inputs = (int8_t *)model_input_ptr(i);
        unsigned input_size = model_input_size(i);
        read_model_input(inputs, input_size, input_files[i]);
    }
    
    // invoke the model
    model_invoke();

    // write output
    for (size_t i = 0; i < num_outputs; i++) {
        int8_t *outputs = (int8_t *)model_output_ptr(i);
        unsigned output_size = model_output_size(i);
        write_model_output(outputs, output_size, output_files[i]);
    }
    return 0;
}

