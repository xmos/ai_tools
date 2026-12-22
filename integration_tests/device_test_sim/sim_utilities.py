"""Compile, run, compare and report for one device_test_sim test case.

Knows nothing about test_sets.yaml or pytest parametrization: every function takes a
sim_parser.Case (or plain values) and does one step of the pipeline.
"""

import csv
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import yaml
from xmos_ai_tools import xformer as xf
from xmos_ai_tools.xinterpreters import TFLMHostInterpreter

cwd = Path(__file__).resolve().parent

# Fixed test settings (not user-configurable).
INT8_RTOL = 0
INT8_ATOL = 1
FLOAT_RTOL = 1e-5
FLOAT_ATOL = 1e-6
FLOAT_RTOL_REDUCTION = 1e-4
FLOAT_ATOL_REDUCTION = 1e-5
RANDOM_SEED = 42

# Ops whose float result depends on the order of many additions (accumulation), so host and
# target may round differently. Their float outputs are compared with the *_REDUCTION tolerances.
# TFLite has no batch-norm op: the converter folds it into CONV_2D / DEPTHWISE_CONV_2D /
# FULLY_CONNECTED, or leaves it as element-wise MUL + ADD, so it is covered by the ops below.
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
    "XS3A": "-O3;-g;-mcmodel=large",
    "VX4B": "-O3;-g",
}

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


# ---------------------------------------------------------------- compile


def get_compile_options(case):
    """xcore-opt options: thread count + architecture + per-model sidecar file."""
    options = [("xcore-thread-count", case.thread_count), *ARCH_XFORMER_OPTIONS[case.arch_target]]
    # Per-model options file next to the model (e.g. vnr_model.yaml), keyed by board name.
    config_path = case.model.with_suffix(".yaml")
    if config_path.is_file():
        with config_path.open() as config_file:
            custom_options = yaml.safe_load(config_file) or {}
        options.extend(custom_options.get(ARCH_BOARD[case.arch_target], {}).items())
    return options


def convert_model(case, exported_model):
    compiler_options = get_compile_options(case)
    print(f"Export options: {compiler_options}")
    # xf.convert swallows xcore-opt failures and returns None
    if xf.convert(case.model, exported_model, compiler_options) != 0:
        raise RuntimeError(f"xcore-opt failed to export {case.model.name}")
    if "unoptimized" in str(xf.__compilation_stderr).lower():
        print(xf.__compilation_stderr)
        print(xf.__compilation_stdout)
        raise RuntimeError("Error exporting the model")


def compile_model_device(model_path, cfg_name, arch_target):
    model_source = os.path.relpath(Path(model_path).resolve(), cwd)
    build_dir = cwd / "build" / cfg_name
    includes_dir = str(Path(model_path).resolve().parent)
    subprocess.run(
        [
            "cmake",
            "-B",
            f"{build_dir}",
            f"-DAPP_HW_TARGET={ARCH_BOARD[arch_target]}",
            f"-DAPP_CXX_SRCS=src/main.cpp;{model_source}",
            f"-DAPP_INCLUDES={includes_dir}",
            f"-DAPP_COMPILER_FLAGS_{cfg_name}={ARCH_COMPILER_FLAGS[arch_target]}",
        ],
        cwd=cwd,
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", cfg_name],
        cwd=cwd,
        check=True,
    )
    return cwd / "bin" / cfg_name / f"test_sim_{cfg_name}.xe"


# ---------------------------------------------------------------- inputs


def generate_input_random(shape, dtype, seed=RANDOM_SEED):
    dtype = np.dtype(dtype)
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.bool_):
        return rng.integers(0, 2, size=shape, dtype=np.uint8).astype(dtype)
    if np.issubdtype(dtype, np.floating):
        return rng.random(shape).astype(dtype)
    limits = np.iinfo(dtype)
    return rng.integers(limits.min, limits.max, size=shape, dtype=dtype, endpoint=True)


def generate_input(shape, dtype, input_mode="random"):
    if input_mode == "random":
        return generate_input_random(shape, dtype)
    if input_mode == "zero":
        return np.zeros(shape, dtype=dtype)
    assert input_mode in ("min", "max")
    if np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.bool_):
        minimum, maximum = 0, 1
    else:
        limits = np.iinfo(dtype)
        minimum, maximum = limits.min, limits.max
    value = minimum if input_mode == "min" else maximum
    return np.full(shape, value, dtype=dtype)


@functools.lru_cache(maxsize=None)
def model_op_names(model_path):
    """Names of the ops a .tflite model uses: builtin names (CONV_2D, ...) and custom op codes."""
    from tensorflow.lite.python import schema_py_generated as schema

    builtin_names = {code: name for name, code in vars(schema.BuiltinOperator).items()
                     if not name.startswith("_")}
    model = schema.ModelT.InitFromObj(
        schema.Model.GetRootAsModel(Path(model_path).read_bytes(), 0))
    names = set()
    for op_code in model.operatorCodes or []:
        if op_code.customCode:
            names.add(op_code.customCode.decode())
        else:
            # builtin codes above 127 are only in builtinCode; older files only set the deprecated field
            names.add(builtin_names[max(op_code.builtinCode, op_code.deprecatedBuiltinCode)])
    return frozenset(names)


def has_reduction_op(model_path):
    return not REDUCTION_OPS.isdisjoint(model_op_names(str(model_path)))


def prepare_inputs_outputs(model_path, work_dir, input_mode="random", source_model=None):
    """Write the input files and name the output files.

    source_model: the original model, checked for reduction ops (default: model_path). The original
    is used because xformer replaces converted ops with XC_* custom ops.
    """
    interpreter = TFLMHostInterpreter()
    reduction = has_reduction_op(source_model or model_path)

    try:
        interpreter.set_model(model_path=str(model_path))
        input_files = []
        host_output_files = []
        device_output_files = []
        for idx, input_details in enumerate(interpreter.get_input_details()):
            inputs = generate_input(input_details["shape"], input_details["dtype"], input_mode)
            file_name = work_dir / f"input_{idx}.bin"
            inputs.tofile(file_name)
            input_files.append(file_name)

        for idx, _ in enumerate(interpreter.get_output_details()):
            host_output_files.append(work_dir / f"output_{idx}.bin")
            device_output_files.append(work_dir / f"device_output_{idx}.bin")

        return input_files, host_output_files, device_output_files, reduction
    finally:
        interpreter.close()


# ---------------------------------------------------------------- run


def run_model_host(model_path, input_files, output_files):
    """xformer output on the host TFLM interpreter:
    XC_* custom ops -> lib_nn portable C; unconverted built-ins -> TFLM reference kernels."""
    interpreter = TFLMHostInterpreter()
    try:
        interpreter.set_model(model_path=str(model_path))

        input_info = []
        for idx, host_input_details in enumerate(interpreter.get_input_details()):
            file_name = input_files[idx]
            inputs = np.fromfile(file_name, dtype=host_input_details["dtype"]).reshape(host_input_details["shape"])
            interpreter.set_tensor(idx, inputs)
            input_info.append((host_input_details, file_name))

        interpreter.invoke()

        output_info = []
        for idx, output_details in enumerate(interpreter.get_output_details()):
            outputs = interpreter.get_tensor(output_details["index"]).copy()
            file_name = output_files[idx]
            outputs.tofile(file_name)
            output_info.append((output_details, file_name))

        return input_info, output_info
    finally:
        interpreter.close()


def run_model_reference(model, input_files, output_files):
    """ORIGINAL model (no xcore-opt) on TensorFlow Lite, in-process on the host.
    Backend: TFLite's builtin reference kernels (BUILTIN_REF; no XNNPACK/optimised kernels)."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_path=str(model),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    interp.allocate_tensors()

    for idx, ref_input_details in enumerate(interp.get_input_details()):
        inputs = np.fromfile(input_files[idx], dtype=ref_input_details["dtype"]).reshape(ref_input_details["shape"])
        interp.set_tensor(ref_input_details["index"], inputs)

    interp.invoke()

    ref_out_files = []
    for idx, ref_output_details in enumerate(interp.get_output_details()):
        outputs = interp.get_tensor(ref_output_details["index"])
        outputs.tofile(output_files[idx])
        ref_out_files.append((ref_output_details, output_files[idx]))
    return ref_out_files


def run_model_xsim(model_binary_path, work_dir):
    """Device build in xsim: XC_* ops -> lib_nn xcore implementations (VPU asm);
    unconverted built-ins -> TFLM kernels built for xcore. Inputs/outputs via work_dir files."""
    result = subprocess.run(
        ["xsim", str(model_binary_path)],
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    print(result.stdout, end="")


def set_error_thresholds(dtype, has_reduction_op):
    if np.issubdtype(dtype, np.floating):
        if has_reduction_op:
            return FLOAT_RTOL_REDUCTION, FLOAT_ATOL_REDUCTION
        return FLOAT_RTOL, FLOAT_ATOL
    return INT8_RTOL, INT8_ATOL


# ---------------------------------------------------------------- pipeline


def model_driver(case):
    """Export, build and run one case. Returns [(host_outputs, target_outputs), ...] per output."""
    build_dir = cwd / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="device_sim_", dir=build_dir))
    cfg_name = work_dir.name
    exported_model = work_dir / "model.tflite"
    print(f"Case: {case.id}")
    print(f"Work directory: {work_dir}")

    convert_model(case, exported_model)

    model_binary_path = None
    if case.device_target == "xsim":
        model_binary_path = compile_model_device(str(exported_model) + ".cpp", cfg_name, case.arch_target)
    elif case.device_target != "ref":
        raise NotImplementedError(f"device_target {case.device_target!r} has no runner yet")

    input_files, host_output_files, target_output_files, reduction = prepare_inputs_outputs(
        exported_model, work_dir, case.input_mode, source_model=case.model)

    _, host_outputs_info = run_model_host(exported_model, input_files, host_output_files)

    if case.device_target == "ref":
        run_model_reference(case.model, input_files, target_output_files)
    else:
        run_model_xsim(model_binary_path, work_dir)

    out_pairs = []
    for idx, (output_details, host_out_file) in enumerate(host_outputs_info):
        dtype, shape = output_details["dtype"], output_details["shape"]
        host_outputs = np.fromfile(host_out_file, dtype=dtype).reshape(shape)
        target_outputs = np.fromfile(target_output_files[idx], dtype=dtype).reshape(shape)
        out_pairs.append((host_outputs, target_outputs))
    
    return out_pairs, reduction


# ---------------------------------------------------------------- compare


def compare_outputs(out_pairs, has_reduction_op):
    """Compare every output pair. Returns (all_match, per-output statistics for the report)."""
    is_match = []
    outputs = []
    for idx, (host_outputs, sim_outputs) in enumerate(out_pairs):
        rtol, atol = set_error_thresholds(host_outputs.dtype, has_reduction_op)
        host_values = host_outputs.astype(np.float64)
        sim_values = sim_outputs.astype(np.float64)

        differences = np.abs(sim_values - host_values)
        matches = np.isclose(sim_values, host_values, rtol=rtol, atol=atol, equal_nan=True)
        max_diff = float(differences.max(initial=0))
        mean_diff = float(differences.mean()) if differences.size else 0
        outside_tolerance = int(np.count_nonzero(~matches))

        print(f"Output #{idx}: dtype={host_outputs.dtype} shape={host_outputs.shape}")
        print(f"max_diff={max_diff} mean_diff={mean_diff} "
              f"outside_tol={outside_tolerance}/{differences.size} rtol={rtol} atol={atol}")

        is_match.append(bool(matches.all()))

        first_pos = first_host = first_sim = ""
        if not is_match[-1]:
            # first mismatch: flat index of the first False -> N-d position in the output tensor
            first_flat = int(np.flatnonzero(~matches)[0])
            first_pos = tuple(int(i) for i in np.unravel_index(first_flat, host_outputs.shape))
            first_host = host_values[first_pos].item()
            first_sim = sim_values[first_pos].item()
            print(f"first mismatch at index {first_pos} (flat {first_flat}): "
                  f"host={first_host} sim={first_sim} diff={differences.flat[first_flat]}")

        outputs.append({
            "output_no": idx,
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "values_outside_tolerance": outside_tolerance,
            "output_elements": int(differences.size),
            "rtol": rtol,
            "atol": atol,
            "first_mismatch_index": str(first_pos),
            "first_mismatch_host": first_host,
            "first_mismatch_sim": first_sim,
        })

    print("All outputs match." if all(is_match) else "Error! Some outputs do not match. see report for details.")
    return all(is_match), outputs

# ---------------------------------------------------------------- report


def report_rows(results):
    """One row per (test, output); a test that stopped before comparing still gets one row."""
    rows = []
    for test_row in results.values():
        base = {k: v for k, v in test_row.items() if k != "outputs"}
        rows.extend({**base, **out} for out in (test_row.get("outputs") or [{}]))
    rows.sort(key=lambda r: (r.get("test_set", ""), r["model"], r.get("arch_target", ""),
                             r.get("device_target", ""), r.get("thread_count", 0),
                             r.get("input_mode", ""), r.get("output_no", -1)))
    return rows


def write_report(results, report_path):
    with Path(report_path).open("w", newline="") as report_file:
        writer = csv.DictWriter(report_file, fieldnames=REPORT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report_rows(results))


def summary_lines(results):
    for row in report_rows(results):
        target = "/".join(str(row.get(k, "")) for k in ("arch_target", "device_target", "thread_count", "input_mode"))
        yield (f"{row['status'].upper()} {row['model']} [{target}] "
               f"output={row.get('output_no', '-')} max_diff={row.get('max_abs_diff', '-')} "
               f"outside_tol={row.get('values_outside_tolerance', '-')}")
