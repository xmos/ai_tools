"""device_test_sim: one test per case in test_sets.yaml.

Each case exports the model with xformer, runs the result on the host (TFLM) and compares it with
  ref  - the original model on TFLite reference kernels, or
  xsim - the device build of the exported model, run in xsim.

  sim_parser.py     reads test_sets.yaml into test cases
  sim_utilities.py  export, build, run, compare, report
  conftest.py       command-line options, parametrization, report hooks

Run from the repository root, e.g.:
    pytest integration_tests/device_test_sim/test_device_sim.py --arch-target XS3A --device-target xsim
See conftest.py for all options.
"""

from test_utilities import compare_outputs, model_driver


def test_pipeline(case, request):
    # Report columns (test_set, model, targets, input mode) are added in conftest.py.
    out_pairs, has_reduction_op = model_driver(case)
    all_match, outputs_summary = compare_outputs(out_pairs, has_reduction_op)
    request.node.user_properties.append(("outputs", outputs_summary))
    assert all_match, "outputs differ beyond tolerance, see the report for details"
