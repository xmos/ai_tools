#ifndef INTEGRATION_TESTS_TEST_UTILS_H_
#define INTEGRATION_TESTS_TEST_UTILS_H_

#include <assert.h>
#include <stddef.h>

#include "tensorflow/lite/micro/memory_helpers.h"

static void check_dims(TfLiteTensor *tensor,
                       int dims_len, const int *dims, size_t tensor_bytes)
{
    size_t element_count = 1;
    size_t element_size = 0;

    for (auto i = 0; i < dims_len; i++) {
        element_count *= dims[i];
    }
    tflite_micro::TfLiteTypeSizeOf(tensor->type, &element_size);
    assert(element_count * element_size == tensor_bytes);
}

#endif
