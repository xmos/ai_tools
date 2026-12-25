from pathlib import Path

import numpy as np

cwd = Path(__file__).resolve().parent
FIX_INPUT_FILES = [] # for local debugging: must be in npy format and match the model input shape and dtype and order if offerred here
# Per-architecture build settings.
ARCH_BOARD = {
    "XS3A": "XK-EVK-XU316",
    "VX4B": "XK-EVK-XU416",
}
ARCH_XFORMER_OPTIONS = {
    "XS3A": [],
    "VX4B": [("xcore-target-arch", "VX4B")],
}
ARCH_COMPILER_FLAGS = {
    "XS3A": "-O3;-mcmodel=large",
    "VX4B": "-O3",
}

# test and compare
RANDOM_SEED = 42

ERR_THRESHOLD = {
 "INT8_RTOL": 0,
 "INT8_ATOL": 1,
 "INT16_RTOL_TANH": 0,
 "INT16_ATOL_TANH": 5,
 "FLOAT_RTOL": 1e-5,
 "FLOAT_ATOL": 1e-6,
 "FLOAT_RTOL_REDUCTION": 1e-4,
 "FLOAT_ATOL_REDUCTION": 1e-5
}

# Ops whose float result depends on the order of many additions (accumulation), so host and
# target may round differently. Their float outputs are compared with the *_REDUCTION tolerances.
REDUCTION_OPS = frozenset({
    # reduce
    "MEAN", "SUM", "REDUCE_PROD",
    # convolution
    "CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV", "CONV_3D", "CONV_3D_TRANSPOSE",
    # matmul, including recurrent cells built on it
    "FULLY_CONNECTED", "BATCH_MATMUL",
    "LSTM", "UNIDIRECTIONAL_SEQUENCE_LSTM", "BIDIRECTIONAL_SEQUENCE_LSTM",
    "RNN", "UNIDIRECTIONAL_SEQUENCE_RNN", "BIDIRECTIONAL_SEQUENCE_RNN", "SVDF",
})

def set_err_threshold(dtype, op_names, rtol=None, atol=None):
    """[RTOL, ATOL] for one model output; a value passes if |target - host| <= ATOL + RTOL * |host|.

    dtype: dtype of the output. op_names: names of the ops in the original model.
    rtol, atol: values of the test set in test_sets.yaml; one that is not set (None) gets the default
    chosen here from dtype and op_names.
    """
    if np.issubdtype(dtype, np.floating):
        if not REDUCTION_OPS.isdisjoint(op_names):
            threshold = [ERR_THRESHOLD["FLOAT_RTOL_REDUCTION"], ERR_THRESHOLD["FLOAT_ATOL_REDUCTION"]]
        else:
            threshold = [ERR_THRESHOLD["FLOAT_RTOL"], ERR_THRESHOLD["FLOAT_ATOL"]]
    elif dtype == np.int16 and "TANH" in op_names:
        # int16 only: int8 tanh stays within the INT8 tolerance
        threshold = [ERR_THRESHOLD["INT16_RTOL_TANH"], ERR_THRESHOLD["INT16_ATOL_TANH"]]
    else:
        threshold = [ERR_THRESHOLD["INT8_RTOL"], ERR_THRESHOLD["INT8_ATOL"]]

    if rtol is not None:
        threshold[0] = rtol
    if atol is not None:
        threshold[1] = atol
    return threshold


# Ops that sort or select by value: equal input values may come out in a different order on host and
# target. ARG_MAX / ARG_MIN are not listed: they always pick the first of equal values.
TIE_SENSITIVE_OPS = frozenset({
    "TFLite_Detection_PostProcess",
    "NON_MAX_SUPPRESSION_V4", "NON_MAX_SUPPRESSION_V5",
    "TOPK_V2",
})


# report 
REPORT_FIELDS = (
    "test_set",
    "model",
    "arch_target",
    "device_target",
    "thread_count",
    "input_mode",
    "output_no",
    "status",
    "max_abs_diff",
    "mean_abs_diff",
    "values_outside_tolerance",
    "output_elements",
    "rtol",
    "atol",
    "first_mismatch_index",
    "first_mismatch_host",
    "first_mismatch_sim",
    "error",
)
