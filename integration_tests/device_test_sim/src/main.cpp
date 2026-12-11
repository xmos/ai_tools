#include <stdio.h>
#include <assert.h>

#include "model.tflite.h"
#include "test_utils.h"

static
void get_input(int8_t *inputs, unsigned input_size)
{
    FILE * input_file = fopen("input.bin", "rb");
    assert(input_file != NULL);

    // check size of file should be exact to input
    fseek(input_file, 0, SEEK_END);
    long file_size = ftell(input_file);
    fseek(input_file, 0, SEEK_SET);
    assert(file_size == input_size);

    fread(inputs, 1, input_size, input_file);
    fclose(input_file);
}

static
void set_output(int8_t *outputs, unsigned output_size)
{
    FILE * output_file = fopen("sim_output.bin", "wb");
    assert(output_file != NULL);
    fwrite(outputs, 1, output_size, output_file);
    fclose(output_file);
}

void generic_run_model(void)
{
    model_init(NULL);
    size_t num_inputs = model_inputs();
    size_t num_outputs = model_outputs();

    num_inputs = 1; // the logic before, only process single input
    num_outputs = 1; // the logic before, only process single output

    // check the inputs dims, get inputs
    for (size_t i = 0; i < num_inputs; i++) {
        int8_t *inputs = (int8_t *)model_input_ptr(i);
        unsigned input_size = model_input_size(i);
        get_input(inputs, input_size);

        TfLiteTensor *input_tsr = model_input(i);
        check_dims(input_tsr, input_size);
    }

    // check the outputs dims
    for (size_t i = 0; i < num_outputs; i++) {
        TfLiteTensor *output_tsr = model_output(i);
        unsigned output_size = model_output_size(i);

        check_dims(output_tsr, output_size);
    }
    
    // invoke the model
    model_invoke();
    
    // set output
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
