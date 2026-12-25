"""Compile, run, compare and report for one device_test_sim test case.

Knows nothing about test_sets.yaml or pytest parametrization: every function takes a
FIX_INPUT_FILES = [] # must be in npy format and match the model input shape and dtype and order if offerred here
"""

import contextlib
import csv
import functools
import hashlib
import os
import subprocess
import tempfile
import test_macros
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: no shared builds, see prepare_model()
    fcntl = None

import numpy as np
import yaml
from xmos_ai_tools import xformer as xf
from xmos_ai_tools.xinterpreters import TFLMHostInterpreter


# ---------------------------------------------------------------- get macros
cwd = test_macros.cwd
FIX_INPUT_FILES = test_macros.FIX_INPUT_FILES
RANDOM_SEED = test_macros.RANDOM_SEED
TIE_SENSITIVE_OPS = test_macros.TIE_SENSITIVE_OPS

ARCH_BOARD = test_macros.ARCH_BOARD
ARCH_XFORMER_OPTIONS = test_macros.ARCH_XFORMER_OPTIONS
ARCH_COMPILER_FLAGS = test_macros.ARCH_COMPILER_FLAGS

REPORT_FIELDS = test_macros.REPORT_FIELDS
# ---------------------------------------------------------------- compile


def get_compile_options(case):
    """xcore-opt options: thread count + architecture + per-model sidecar file."""
    options = [("xcore-thread-count", case.thread_count), *ARCH_XFORMER_OPTIONS[case.arch_target]]
    # Per-model options file next to the model (e.g. vnr_model.yaml), keyed by board name.
    config_path = case.model.with_suffix(".yaml")
    if config_path.is_file():
        with config_path.open() as config_file:
            custom_options = yaml.safe_load(config_file) or {}
        model_options = custom_options.get(ARCH_BOARD[case.arch_target], {})
        # xcore-opt silently uses the last value of a repeated option, so the model file would win.
        reserved = {name for name, _ in options} & set(model_options)
        if reserved:
            raise ValueError(f"{config_path}: {sorted(reserved)} must be set in test_sets.yaml, not here")
        options.extend(model_options.items())
    return options


def convert_model(case, exported_model):
    compiler_options = get_compile_options(case)
    print(f"Export options: {compiler_options}")
    # The XMOS detection_postprocess kernel accepts int8 inputs only, but the original model feeds it
    # float32 (after DEQUANTIZE). Its folder holds an int8 version to convert instead, as in ../runner.py.
    special_model = case.model.with_name("special.tflite.xc")
    source_model = special_model if special_model.is_file() else case.model
    # xf.convert swallows xcore-opt failures and returns None
    if xf.convert(source_model, exported_model, compiler_options) != 0:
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


def has_tie_sensitive_op(model_path):
    return not TIE_SENSITIVE_OPS.isdisjoint(model_op_names(str(model_path)))


def deduplicate_inputs(inputs, count=50):
    """Make the `count` highest values unique, in the same order; lower values may still repeat.

    Only the top matters to sort / NMS ops, and int8 has too few levels to make every value unique.
    Float data is returned as is: random floats practically never repeat.
    """
    if not np.issubdtype(inputs.dtype, np.integer):
        return inputs
    count = min(count, inputs.size)
    highest = np.iinfo(inputs.dtype).max
    top = np.argsort(inputs, axis=None, kind="stable")[-count:]
    result = np.minimum(inputs, highest - count)
    result.flat[top] = np.arange(highest - count + 1, highest + 1)
    return result


def prepare_inputs_outputs(model_path, work_dir, input_mode="random", source_model=None,
                           rtol=None, atol=None):
    """Write the input files, name the output files and set the error threshold of every output.

    Returns (input_files, host_output_files, device_output_files, err_thresholds), where
    err_thresholds holds one [RTOL, ATOL] per output, see test_macros.set_err_threshold().

    source_model: the original model, checked for the ops it uses (default: model_path). The original
    is used because xformer replaces converted ops with XC_* custom ops.
    rtol, atol: values set in test_sets.yaml, None to use the defaults per output.
    """
    interpreter = TFLMHostInterpreter()
    source_model = source_model or model_path
    op_names = model_op_names(str(source_model))
    tie_sensitive = has_tie_sensitive_op(source_model)

    try:
        interpreter.set_model(model_path=str(model_path))
        input_files = []
        host_output_files = []
        device_output_files = []
        err_thresholds = []
        for idx, input_details in enumerate(interpreter.get_input_details()):
            if FIX_INPUT_FILES:
                fixed_input_file = Path(FIX_INPUT_FILES[idx])
                inputs = np.load(fixed_input_file)
                assert inputs.shape == tuple(input_details["shape"]) and inputs.dtype == input_details["dtype"], (
                    f"{fixed_input_file}: {inputs.dtype}{inputs.shape} does not match the model input")
            else:
                inputs = generate_input(input_details["shape"], input_details["dtype"], input_mode)
                if input_mode == "random" and tie_sensitive:
                    inputs = deduplicate_inputs(inputs)

            file_name = work_dir / f"input_{idx}.bin"
            inputs.tofile(file_name)
            input_files.append(file_name)

        for idx, output_details in enumerate(interpreter.get_output_details()):
            host_output_files.append(work_dir / f"output_{idx}.bin")
            device_output_files.append(work_dir / f"device_output_{idx}.bin")
            err_thresholds.append(test_macros.set_err_threshold(
                output_details["dtype"], op_names, rtol, atol))

        return input_files, host_output_files, device_output_files, err_thresholds
    finally:
        interpreter.close()


# ---------------------------------------------------------------- run

def has_larq_op(model_path):
    return any(name.startswith("Lce") for name in model_op_names(str(model_path)))


def run_model_host_larq(model, input_files, output_files):
    """ORIGINAL binarized model (Lce* custom ops) on Larq Compute Engine, in-process on the host.
    Backend: LCE's reference bconv kernel; TFLite builtin kernels for the other ops."""
    import larq_compute_engine as lce

    interp = lce.testing.Interpreter(
        Path(model).read_bytes(), num_threads=1, use_reference_bconv=True)
    inputs = [np.fromfile(f, dtype=dtype).reshape(shape)
              for f, dtype, shape in zip(input_files, interp.input_types, interp.input_shapes)]
    outputs = interp.predict(inputs)
    if isinstance(outputs, np.ndarray):  # a single output is returned without a list
        outputs = [outputs]

    ref_out_files = []
    for output, dtype, shape, file_name in zip(
            outputs, interp.output_types, interp.output_shapes, output_files):
        output.astype(dtype, copy=False).tofile(file_name)
        ref_out_files.append(({"dtype": dtype, "shape": shape}, file_name))
    return ref_out_files


def run_model_host_tflite(model, input_files, output_files):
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


def run_model_ref_kernel(model_path, input_files, output_files):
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

        return output_info
    finally:
        interpreter.close()


def run_model_device_kernel(model_binary_path, work_dir):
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


# ---------------------------------------------------------------- pipeline


def build_key(case):
    """Name of the shared build of a case: everything that changes the exported model or the
    device binary (not the input mode, which only changes the input files)."""
    parts = (
        str(case.model),
        case.arch_target,
        ARCH_BOARD[case.arch_target],
        ARCH_COMPILER_FLAGS[case.arch_target],
        repr(get_compile_options(case)),  # thread count, arch, per-model sidecar options
    )
    return "shared_" + hashlib.sha1("\0".join(parts).encode()).hexdigest()[:12]


@contextlib.contextmanager
def exclusive_lock(lock_path):
    """Hold an exclusive lock on lock_path: one process (pytest-xdist worker) at a time."""
    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def export_and_build(case, model_dir, cfg_name):
    """Export the model into model_dir and, for xsim, build the device binary, skipping any step
    already done there. A step's marker file is written only after the step succeeds, so a
    failed or interrupted step is redone by the next case. Returns (exported_model, binary)."""
    exported_model = model_dir / "model.tflite"
    export_done = model_dir / "export.done"
    if export_done.exists():
        print(f"Reusing exported model: {exported_model}")
    else:
        convert_model(case, exported_model)
        export_done.touch()

    if case.device_target != "xsim":
        return exported_model, None
    model_binary_path = cwd / "bin" / cfg_name / f"test_sim_{cfg_name}.xe"
    build_done = model_dir / "build.done"
    if build_done.exists():
        print(f"Reusing device binary: {model_binary_path}")
    else:
        model_binary_path = compile_model_device(str(exported_model) + ".cpp", cfg_name, case.arch_target)
        build_done.touch()
    return exported_model, model_binary_path


def prepare_model(case, work_dir):
    """Exported model and device binary for a case.

    Cases that differ only in input mode share one export and one build in build/<build_key>/,
    made by whichever pytest-xdist worker gets there first while the others wait on its lock.
    Without fcntl (Windows) each case exports and builds in its own work_dir, as before.
    """
    if fcntl is None:
        return export_and_build(case, work_dir, work_dir.name)
    cfg_name = build_key(case)
    model_dir = cwd / "build" / cfg_name
    model_dir.mkdir(exist_ok=True)
    print(f"Shared build directory: {model_dir}")
    with exclusive_lock(model_dir.with_suffix(".lock")):
        return export_and_build(case, model_dir, cfg_name)


def model_driver(case):
    """Export, build and run one case. Returns (out_pairs, err_thresholds):
    one (host_outputs, target_outputs) and one [RTOL, ATOL] per output."""
    if case.device_target not in ("ref", "xsim"):
        raise NotImplementedError(f"device_target {case.device_target!r} has no runner yet")
    build_dir = cwd / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="device_sim_", dir=build_dir))
    print(f"Case: {case.id}")
    print(f"Work directory: {work_dir}")

    exported_model, model_binary_path = prepare_model(case, work_dir)

    input_files, host_output_files, target_output_files, err_thresholds = prepare_inputs_outputs(
        exported_model, work_dir, case.input_mode, source_model=case.model,
        rtol=case.rtol, atol=case.atol)

    run_model_host = run_model_host_larq if has_larq_op(case.model) else run_model_host_tflite
    host_outputs_info = run_model_host(case.model, input_files, host_output_files)
    
    if case.device_target == "ref":
        run_model_ref_kernel(exported_model, input_files, target_output_files)
    else:
        run_model_device_kernel(model_binary_path, work_dir)

    out_pairs = []
    for idx, (output_details, host_out_file) in enumerate(host_outputs_info):
        dtype, shape = output_details["dtype"], output_details["shape"]
        host_outputs = np.fromfile(host_out_file, dtype=dtype).reshape(shape)
        target_outputs = np.fromfile(target_output_files[idx], dtype=dtype).reshape(shape)
        out_pairs.append((host_outputs, target_outputs))
    
    return out_pairs, err_thresholds


# ---------------------------------------------------------------- compare


def compare_outputs(out_pairs, err_thresholds):
    """Compare every output pair within its [RTOL, ATOL]. Returns (all_match, per-output statistics for the report)."""
    is_match = []
    outputs = []
    for idx, ((host_outputs, sim_outputs), (rtol, atol)) in enumerate(
            zip(out_pairs, err_thresholds, strict=True)):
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
