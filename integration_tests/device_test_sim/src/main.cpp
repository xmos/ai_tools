#include <stdio.h>
#include <assert.h>

#include "model.tflite.h"
#include "test_utils.h"

void generic_run_model(void)
{
    model_init(NULL);

    // check the inputs dims
    inputs_dim_check();

    // check the outputs dims
    outputs_dim_check();

    // get inputs
    size_t num_inputs = model_inputs();
    num_inputs = 1; // TODO: handle multiple inputs if needed

    for (size_t i = 0; i < num_inputs; i++) {
        int8_t *inputs = (int8_t *)model_input_ptr(i);
        unsigned input_size = model_input_size(i);
        get_input(inputs, input_size);
    }
    
    // invoke the model
    model_invoke();

    // set output
    size_t num_outputs = model_outputs();
    num_outputs = 1; // TODO: handle multiple outputs if needed

    for (size_t i = 0; i < num_outputs; i++) {
        int8_t *outputs = (int8_t *)model_output_ptr(i);
        unsigned output_size = model_output_size(i);
        set_output(outputs, output_size);
    }
    return;
}


int main(void) {
    generic_run_model();
    return 0;
}
