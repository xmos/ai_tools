import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from xmos_ai_tools import xformer as xf
from xmos_ai_tools.xinterpreters import TFLMHostInterpreter

cwd = Path(__file__).resolve().parent

THREAD_COUNT = 1
INT8_RTOL = 0
INT8_ATOL = 1
FLOAT_RTOL = 1e-5
FLOAT_ATOL = 1e-6
RANDOM_SEED = 42
MODEL_FOLDER = cwd.parent / "models"

reference_targets = {
    "REF-XS3": "XK-EVK-XU316",
    "REF-VX4": "XK-EVK-XU416",
}

compile_options = {
    "XK-EVK-XU316": [("xcore-thread-count", THREAD_COUNT)],
    "XK-EVK-XU416": [
        ("xcore-thread-count", THREAD_COUNT),
        ("xcore-target-arch", "VX4B"),
    ],
}

compiler_flags = {
    "XK-EVK-XU316": "-O3;-g;-fcmdline-buffer-bytes=512;-mcmodel=large",
    "XK-EVK-XU416": "-O3;-g;-fcmdline-buffer-bytes=512",
}


def get_model_files():
    with (cwd / "models.yaml").open() as model_list:
        patterns = yaml.safe_load(model_list)
    models = []
    for pattern in patterns:
        matches = sorted(MODEL_FOLDER.rglob(pattern))
        models.extend(matches)
    return models


def should_xfail_test(hw_target, model_file, input_mode):
    model_name = str(model_file.relative_to(MODEL_FOLDER))
    with (cwd / "xfail.yaml").open() as xfail_list:
        return any(
            (case["target"], case["model"], case["input_mode"])
            == (hw_target, model_name, input_mode)
            for case in yaml.safe_load(xfail_list) or []
        )


def compile_model_device(model_path, cfg_name, hw_target="XK-EVK-XU316"):
    model_source = os.path.relpath(Path(model_path).resolve(), cwd)
    build_dir = cwd / "build" / cfg_name
    includes_dir = str(Path(model_path).resolve().parent)
    flags = compiler_flags.get(hw_target, compiler_flags["XK-EVK-XU316"])
    subprocess.run(
        [
            "cmake",
            "-B",
            f"{build_dir}",
            f"-DAPP_HW_TARGET={hw_target}",
            f"-DAPP_CXX_SRCS=src/main.cpp;{model_source}",
            f"-DAPP_INCLUDES={includes_dir}",
            f"-DAPP_COMPILER_FLAGS_{cfg_name}={flags}",
        ],
        cwd=cwd,
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", cfg_name],
        cwd=cwd,
        check=True,
    )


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


def get_tolerances(dtype):
    if np.issubdtype(dtype, np.floating):
        return FLOAT_RTOL, FLOAT_ATOL
    return INT8_RTOL, INT8_ATOL

def prepare_inputs_outputs(model_path, work_dir, input_mode="random"):
    interpreter = TFLMHostInterpreter()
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
            host_file_name = work_dir / f"output_{idx}.bin"
            host_output_files.append(host_file_name)

            device_file_name = work_dir / f"device_output_{idx}.bin"
            device_output_files.append(device_file_name)


        return input_files, host_output_files, device_output_files
    finally:
        interpreter.close()


def run_model_host(model_path, input_files, output_files):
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
    import tensorflow as tf
    # Use TFLite's builtin kernels
    interp = tf.lite.Interpreter(
        model_path=str(model),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )
    interp.allocate_tensors()

    ref_inputs = interp.get_input_details()
    for idx, ref_input_details in enumerate(ref_inputs):
        file_name = input_files[idx]

        inputs = np.fromfile(file_name, dtype=ref_input_details["dtype"]).reshape(ref_input_details["shape"])
        interp.set_tensor(ref_input_details["index"], inputs)

    interp.invoke()

    ref_out_files = []
    ref_outputs = interp.get_output_details()
    for idx, ref_output_details in enumerate(ref_outputs):
        file_name = output_files[idx]

        outputs = interp.get_tensor(ref_output_details["index"])
        outputs.tofile(file_name)
        ref_out_files.append((ref_output_details, file_name))

    return ref_out_files


def run_model_device(cfg_name, work_dir, input_files, output_files):
    binary_path = cwd / "bin" / cfg_name / f"test_sim_{cfg_name}.xe"
    args = [f.name for f in input_files] + [f.name for f in output_files]
    result = subprocess.run(
        ["xsim", "--args", str(binary_path), *args],
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    print(result.stdout, end="")


def get_compile_options(model_path: Path, hw_target):
    hw_target = reference_targets.get(hw_target, hw_target)
    options = compile_options.get(hw_target, compile_options["XK-EVK-XU316"]).copy()
    config_path = model_path.with_suffix(".yaml")
    if config_path.is_file():
        with config_path.open() as config_file:
            custom_options = yaml.safe_load(config_file) or {}
        options.extend(custom_options.get(hw_target, {}).items())
    return options


def pipeline_model(model_path: Path, hw_target="XK-EVK-XU316", input_mode="random"):
    build_dir = cwd / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="device_sim_", dir=build_dir))
    cfg_name = work_dir.name
    exported_model = work_dir / "model.tflite"
    exported_model_cpp = str(exported_model) + ".cpp"
    host_file = work_dir / "host_output.bin"
    sim_file = work_dir / "sim_output.bin"
    print(f"Model: {model_path.name}; target: {hw_target}; input: {input_mode}")
    print(f"Work directory: {work_dir}")

    # get compiler opts
    compiler_options = get_compile_options(model_path, hw_target)
    print(f"Export options: {compiler_options}")

    # export
    # xf.convert swallows xcore-opt failures and returns None
    if xf.convert(model_path, exported_model, compiler_options) != 0:
        raise RuntimeError(f"xcore-opt failed to export {model_path.name}")
    
    if "unoptimized" in str(xf.__compilation_stderr).lower():
        print(xf.__compilation_stderr)
        print(xf.__compilation_stdout)
        raise RuntimeError(f"Error exporting the model")
    
    # build device
    if hw_target not in reference_targets:
        compile_model_device(exported_model_cpp, cfg_name, hw_target)

    # prepare inputs and outputs for both sides
    input_files, host_output_files, device_output_files = prepare_inputs_outputs(exported_model, work_dir, input_mode)

    # run both
    id, od = run_model_host(exported_model, input_files, host_output_files)

    if hw_target in reference_targets:
        ref_od = run_model_reference(model_path, input_files, device_output_files)
    else:
        run_model_device(cfg_name, work_dir, input_files, device_output_files)

    out_pair_to_compare = []
    for idx, (host_output_details, host_out_file) in enumerate(od):
        output_dtype = host_output_details["dtype"]
        output_shape = host_output_details["shape"]

        host_outputs = np.fromfile(host_out_file, dtype=output_dtype).reshape(output_shape)

        device_outputs = np.fromfile(device_output_files[idx], dtype=output_dtype).reshape(output_shape)

        out_pair_to_compare.append((host_outputs, device_outputs))

    return out_pair_to_compare

def compare_outputs(out_pair, request):
    props = dict(request.node.user_properties)
    model_file = props["model"]       
    hw_target  = props["hw_target"]
    input_mode = props["input_mode"]

    is_match = []

    for idx, (host_outputs, sim_outputs) in enumerate(out_pair):
        print(f"Comparing outputs #{idx}")

        rtol, atol = get_tolerances(host_outputs.dtype)
        
        host_values = host_outputs.astype(np.float64)
        sim_values = sim_outputs.astype(np.float64)
        

        is_match.append(np.allclose(sim_values, host_values, rtol=rtol, atol=atol, equal_nan=True))

        if not is_match[-1]:
            differences = np.abs(sim_values - host_values)
            matches = np.isclose(sim_values, host_values, rtol=rtol, atol=atol, equal_nan=True)
    
            max_diff = float(differences.max(initial=0))
            mean_diff = float(differences.mean()) if differences.size else 0
            outside_tolerance = int(np.count_nonzero(~matches))

            # first mismatch: flat index of the first False -> N-d position in the output tensor
            first_flat = int(np.flatnonzero(~matches)[0])
            first_pos = tuple(int(i) for i in np.unravel_index(first_flat, host_outputs.shape))
            first_host = host_values[first_pos].item()    # the values actually compared
            first_sim = sim_values[first_pos].item()

            request.node.user_properties.extend(
                [
                    ("first_mismatch_output", idx),
                    ("first_mismatch_index", str(first_pos)),
                    ("first_mismatch_host", first_host),
                    ("first_mismatch_sim", first_sim),
                ]
            )
            request.node.user_properties.extend(
                [
                    ("max_abs_diff", max_diff),
                    ("mean_abs_diff", mean_diff),
                    ("values_outside_tolerance", outside_tolerance),
                    ("output_elements", int(differences.size)),
                    ("rtol", rtol),
                    ("atol", atol),
                ]
            )
            print(f"Model: {model_file}; target: {hw_target}")
            print(f"Input mode: {input_mode}; Output dtype: {host_outputs.dtype}; shape: {host_outputs.shape}")
            print(
                f"max_diff={max_diff} mean_diff={mean_diff} "
                f"outside_tol={outside_tolerance}/{differences.size} rtol={rtol} atol={atol}"
            )
            print(
                f"first mismatch at index {first_pos} (flat {first_flat}): "
                f"host={first_host} sim={first_sim} diff={differences.flat[first_flat]}"
            )
    if all(is_match):
        print("All outputs match.")
    else:
        print("Error! Some outputs do not match. see above for details.")

    return all(is_match)

@pytest.mark.parametrize("input_mode", ["random", "min", "max", "zero"])
@pytest.mark.parametrize(
    "model_file",
    get_model_files(),
    ids=lambda model: str(model.relative_to(MODEL_FOLDER)),
)

def test_pipeline(model_file, input_mode, request):
    hw_target = request.config.getoption("hw_target")
    model_name = str(model_file.relative_to(MODEL_FOLDER))
    if should_xfail_test(hw_target, model_file, input_mode):
        request.node.add_marker(pytest.mark.xfail(strict=True))
    request.node.user_properties.append(("model", model_name))
    request.node.user_properties.append(("hw_target", hw_target))
    request.node.user_properties.append(("input_mode", input_mode))

    out_pair = pipeline_model(model_file, hw_target, input_mode)
    assert compare_outputs(out_pair, request)
    


if __name__ == "__main__":
    model_path = MODEL_FOLDER / "8x8/test_add/test_add_0.tflite"
    out_pair = pipeline_model(model_path)
    for idx, (host_outputs, sim_outputs) in enumerate(out_pair):
        print(f"Comparing outputs #{idx} for input mode: random")
        host_outputs, sim_outputs = out_pair[idx]
        rtol, atol = get_tolerances(host_outputs.dtype)
        np.testing.assert_allclose(sim_outputs, host_outputs, rtol=rtol, atol=atol)

    print(f"PASS: {model_path.name}")
