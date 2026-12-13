#ifndef INTEGRATION_TESTS_TEST_UTILS_H_
#define INTEGRATION_TESTS_TEST_UTILS_H_

#include <assert.h>
#include <stddef.h>

#include "tensorflow/lite/micro/memory_helpers.h"
#include "model.tflite.h"

static void check_dims(TfLiteTensor *tensor, int dims_len, int *dims, size_t tensor_bytes)
{
    size_t element_count = 1;
    size_t element_size = 0;

    for (auto i = 0; i < dims_len; i++) {
        element_count *= dims[i];
    }
    tflite_micro::TfLiteTypeSizeOf(tensor->type, &element_size);
    assert(element_count * element_size == tensor_bytes);
}

static void inputs_dim_check() {
    size_t num_inputs = model_inputs();
    num_inputs = 1; // TODO: handle multiple inputs if needed

    for (size_t i = 0; i < num_inputs; i++) {
        unsigned input_size = model_input_size(i);
        TfLiteTensor *input_tsr = model_input(i);

        int dims_len = model_input_dims_len(i);
        int *dims = model_input_dims(i);

        check_dims(input_tsr, dims_len, dims, input_size);
    }
    return;
}

static void outputs_dim_check() {
    size_t num_outputs = model_outputs();
    num_outputs = 1; // TODO: handle multiple outputs if needed

    for (size_t i = 0; i < num_outputs; i++) {
        TfLiteTensor *output_tsr = model_output(i);
        unsigned output_size = model_output_size(i);

        int dims_len = model_output_dims_len(i);
        int *dims = model_output_dims(i);

        check_dims(output_tsr, dims_len, dims, output_size);
    }
    return;
}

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

#endif
