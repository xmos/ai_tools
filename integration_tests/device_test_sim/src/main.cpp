#include <stdio.h>
#include <assert.h>

#include "model.tflite.h"
#include "test_utils.h"

int main()
{
    model_init(NULL);

    // check the inputs dims
    inputs_dim_check();

    // check the outputs dims
    outputs_dim_check();

    size_t num_inputs = model_inputs();
    size_t num_outputs = model_outputs();

    char input_file_name[64];
    char output_file_name[64];

    // read inputs
    for (size_t i = 0; i < num_inputs; i++) {
        int8_t *inputs = (int8_t *)model_input_ptr(i);
        unsigned input_size = model_input_size(i);
        snprintf(input_file_name, sizeof(input_file_name), "input_%u.bin", (unsigned)i); // must match the name format in prepare_inputs_outputs()
        read_model_input(inputs, input_size, input_file_name);
    }
    
    // invoke the model
    model_invoke();

    // write output
    for (size_t i = 0; i < num_outputs; i++) {
        int8_t *outputs = (int8_t *)model_output_ptr(i);
        unsigned output_size = model_output_size(i);
        snprintf(output_file_name, sizeof(output_file_name), "device_output_%u.bin", (unsigned)i); // must match the name format in prepare_inputs_outputs() 
        write_model_output(outputs, output_size, output_file_name);
    }
    return 0;
}

