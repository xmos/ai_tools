"""Flash test: a model whose weights come from QSPI flash must give the same output as
the host interpreter, on seeded random inputs. Runs in xsim (simulated flash) or on a
board (the image written with xflash). Also reports the init time, the first invoke
time and the warm (repeated) invoke time.

The models are listed in models.yaml. Each is exported and built once per session
(conftest.py), then the app runs once per (model, seed).

Run with the target's tools loaded (15.3.1 for XS3, slipgate for VX4):

    pytest integration_tests/device_test_flash --hw-target XK-EVK-XU316 -n auto
    pytest integration_tests/device_test_flash --hw-target XK-EVK-XU416 -n auto

On hardware, name the board's xTAG explicitly (see "xrun -l"). Runs are serial, and the
board is reflashed whenever the model changes. The app prints over xSCOPE: JTAG syscalls
(xrun --io) pause the tile and can corrupt a flash transaction under way.

    pytest integration_tests/device_test_flash --hw-target XK-EVK-XU316 --run-on hw --adapter-id <id>

Add -k <name> to pick models.
"""

import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
import yaml
from xmos_ai_tools import xformer as xf
from xmos_ai_tools.xinterpreters import TFLMHostInterpreter

cwd = Path(__file__).resolve().parent
REPO = cwd.parents[1]
REFERENCE_CLOCK_HZ = 100_000_000  # get_reference_time() rate on XS3 and VX4

DEFAULT_SEEDS = 8
BUILD_JOBS = 4
XSIM_TIMEOUT_S = 1200  # one xsim run; guards against a hang
XRUN_TIMEOUT_S = 300  # one xrun run (input over JTAG, then the model)
XFLASH_TIMEOUT_S = 600

# Same tolerances as device_test_sim
INT_RTOL, INT_ATOL = 0, 1
FLOAT_RTOL, FLOAT_ATOL = 1e-5, 1e-6

TARGET_SHORT = {"XK-EVK-XU316": "xs3", "XK-EVK-XU416": "vx4"}
EXPORT_OPTIONS = {
    "XK-EVK-XU316": [],
    "XK-EVK-XU416": [("xcore-target-arch", "VX4A")],
}

# Command templates, formatted with the paths below
CMAKE_CONFIGURE = (
    "cmake -G 'Unix Makefiles' -B {build_dir} -DAPP_HW_TARGET={hw_target} "
    "-DMODEL_DIR={model_dir} -DAPP_CONFIG={config} '-DEXTRA_FLAGS={extra_flags}'"
)
CMAKE_BUILD = "cmake --build {build_dir} --target {config}"
XSIM = "xsim --xscope '-offline {trace}' --plugin QSPI.so '{plugin_args} XS1_PORT_1B XS1_PORT_1C XS1_PORT_4B' --args {xe} {input} sim"
XFLASH = "xflash --adapter-id {adapter_id} --target {hw_target} --data {image}"
XRUN = "xrun --xscope --adapter-id {adapter_id} --args {xe} {input} hw"

# QSPI flash plugin arguments per target. The 15.3.1 plugin takes the image through an
# XML file and has no SFDP table (the XS3 app describes the flash instead).
QSPI_PLUGIN_ARGS = {
    "XK-EVK-XU316": "-xml {xml}",
    "XK-EVK-XU416": "-sfdp -name {image}",
}
QSPI_XML = '<SPIFlash size="0x400000" addressBytes="3"><Load name="{image}"/></SPIFlash>\n'

# Marker files a build leaves for the tests (xdist workers don't share memory)
BUILD_ERROR = "build_error.txt"
NO_FLASH_WEIGHTS = "no_flash_weights.txt"


# --- Models ------------------------------------------------------------------------

class Model:
    """One models.yaml entry, for one target."""

    def __init__(self, entry, hw_target):
        self.path = REPO / entry["model"]
        self.name = self.path.stem
        self.seeds = entry.get("seeds", DEFAULT_SEEDS)
        self.xsim_seeds = entry.get("xsim_seeds", self.seeds)
        self.hw_target = hw_target
        self.config = f"{TARGET_SHORT[hw_target]}_{re.sub(r'[^A-Za-z0-9_]', '_', self.name)}"
        self.dir = cwd / "build" / hw_target / self.name
        self.xe = cwd / "bin" / self.config / f"test_flash_{self.config}.xe"

    def file(self, name):
        return self.dir / name


def load_models(hw_target):
    with (cwd / "models.yaml").open() as f:
        return [Model(entry, hw_target) for entry in yaml.safe_load(f)]


# --- Build ----------------------------------------------------------------------------

def _run(template, timeout=None, **paths):
    """Format a command template with paths, run it in this folder, return its stdout."""
    command = [argument.format(**paths) for argument in shlex.split(template)]
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def _export_options(model):
    """Target options plus any from <model>.yaml (as in device_test_sim)."""
    options = [("xcore-weights-file", model.file("model.params"))] + EXPORT_OPTIONS[model.hw_target]
    config = model.path.with_suffix(".yaml")
    if config.is_file():
        custom = yaml.safe_load(config.read_text()) or {}
        options.extend(custom.get(model.hw_target, {}).items())
    return options


def _export(model):
    """Export the model with its weights in a flash image. Returns False when there is
    nothing to build. Leaves a marker file instead of raising, so a bad model fails only
    its own tests."""
    model.dir.mkdir(parents=True, exist_ok=True)
    for marker in (BUILD_ERROR, NO_FLASH_WEIGHTS):
        model.file(marker).unlink(missing_ok=True)
    try:
        diagnostics = StringIO()
        with redirect_stdout(diagnostics), redirect_stderr(diagnostics):
            result = xf.convert(model.path, model.file("model.tflite"), _export_options(model))
        if result != 0:
            raise RuntimeError(f"xcore-opt failed:\n{diagnostics.getvalue()}")
        params = model.file("model.params")
        if not params.is_file() or params.stat().st_size == 0:
            model.file(NO_FLASH_WEIGHTS).write_text("xcore-opt put no weights in flash\n")
            return False
        xf.generate_flash(output_file=model.file("flash.bin"),
                          model_files=[model.file("model.tflite")], param_files=[params])
        model.file("qspi.xml").write_text(QSPI_XML.format(image=model.file("flash.bin")))
        return True
    except Exception as e:  # noqa: BLE001 - reported by the model's tests
        model.file(BUILD_ERROR).write_text(f"export: {e}")
        return False


def _compile(model):
    """Build the app for an exported model (its own cmake folder and binary)."""
    try:
        cmake_dir = model.file("cmake")
        _run(CMAKE_CONFIGURE, build_dir=cmake_dir, hw_target=model.hw_target,
             model_dir=model.dir.relative_to(cwd), config=model.config, extra_flags=EXTRA_FLAGS)
        _run(CMAKE_BUILD, build_dir=cmake_dir, config=model.config)
    except Exception as e:  # noqa: BLE001 - reported by the model's tests
        model.file(BUILD_ERROR).write_text(f"build: {e}")


EXTRA_FLAGS = ""  # extra app compiler flags (conftest --extra-flags), e.g. -DTFLMC_PRINT_TENSORS


def build_all(models):
    """Build every model (once per session, before any xdist worker starts). Exports run
    one at a time (xformer keeps its output in module globals); app builds in parallel."""
    exported = [model for model in models if _export(model)]
    with ThreadPoolExecutor(BUILD_JOBS) as pool:
        list(pool.map(_compile, exported))


# --- Run ------------------------------------------------------------------------------

_flashed = {}  # adapter_id -> flash image currently on that board (hardware runs are serial)


def _flash(model, adapter_id):
    image = model.file("flash.bin")
    if _flashed.get(adapter_id) != image:
        _flashed.pop(adapter_id, None)  # unknown if xflash fails part-way
        _run(XFLASH, timeout=XFLASH_TIMEOUT_S, adapter_id=adapter_id,
             hw_target=model.hw_target, image=image)
        _flashed[adapter_id] = image


def _xsim_stdout(model, input_file):
    """Run the app in xsim on input_file, with the flash plugin holding the image."""
    plugin_args = QSPI_PLUGIN_ARGS[model.hw_target].format(
        xml=model.file("qspi.xml"), image=model.file("flash.bin"))
    trace = input_file.with_suffix(".xmt")  # xSCOPE record file; stdout still reaches us
    return _run(XSIM, timeout=XSIM_TIMEOUT_S, plugin_args=plugin_args, xe=model.xe, input=input_file,
                trace=trace)


def _xrun_stdout(model, adapter_id, input_file):
    """Run the app on the board behind adapter_id, flashing the model's image first."""
    _flash(model, adapter_id)
    return _run(XRUN, timeout=XRUN_TIMEOUT_S, adapter_id=adapter_id, xe=model.xe, input=input_file)


def _random_input(details, seed):
    """Seeded random input of the tensor's shape and type."""
    rng = np.random.default_rng(seed)
    dtype = np.dtype(details["dtype"])
    if np.issubdtype(dtype, np.floating):
        return rng.random(details["shape"]).astype(dtype)
    limits = np.iinfo(dtype)
    return rng.integers(limits.min, limits.max, size=details["shape"], dtype=dtype, endpoint=True)


def _host_run(model, seed):
    """Input and expected output: the host interpreter on the exported model and params."""
    interpreter = TFLMHostInterpreter()
    try:
        interpreter.set_model(model_path=str(model.file("model.tflite")),
                              params_path=str(model.file("model.params")))
        inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            pytest.skip(f"the app runs one input and one output ({len(inputs)} in, {len(outputs)} out)")
        data = _random_input(inputs[0], seed)
        interpreter.set_tensor(inputs[0]["index"], data)
        interpreter.invoke()
        expected = interpreter.get_tensor(outputs[0]["index"]).copy()
    finally:
        interpreter.close()
    return data, expected


def _parse_output(stdout, like):
    """The app's OUTPUT_HEX bytes, as an array shaped and typed like `like`."""
    raw = bytes.fromhex(re.search(r"^OUTPUT_HEX: ([0-9a-f]*)$", stdout, re.MULTILINE).group(1))
    return np.frombuffer(raw, dtype=like.dtype).reshape(like.shape)


def _parse_ms(stdout, name):
    """Times in ms from the app's "<name>: <ticks> ..." line."""
    ticks = re.search(rf"^{name}:([ \d]*)$", stdout, re.MULTILINE).group(1).split()
    return [int(t) * 1000 / REFERENCE_CLOCK_HZ for t in ticks]


def _tolerances(dtype):
    return (FLOAT_RTOL, FLOAT_ATOL) if np.issubdtype(dtype, np.floating) else (INT_RTOL, INT_ATOL)


def test_flash_model(model, seed, request, record_property):
    record_property("model", model.name)
    record_property("seed", seed)
    for marker, act in ((BUILD_ERROR, pytest.fail), (NO_FLASH_WEIGHTS, pytest.skip)):
        if model.file(marker).is_file():
            act(model.file(marker).read_text())

    data, expected = _host_run(model, seed)
    input_file = model.file(f"input_{seed}.bin")
    data.tofile(input_file)
    if request.config.getoption("run_on") == "hw":
        stdout = _xrun_stdout(model, request.config.getoption("adapter_id"), input_file)
    else:
        stdout = _xsim_stdout(model, input_file)

    repeat_ms = _parse_ms(stdout, "REPEAT_INVOKE_TICKS")
    record_property("init_ms", _parse_ms(stdout, "INIT_TICKS")[0])
    record_property("invoke_ms", _parse_ms(stdout, "INVOKE_TICKS")[0])
    record_property("repeat_invoke_ms", sum(repeat_ms) / len(repeat_ms))
    record_property("flash_bytes", model.file("flash.bin").stat().st_size)

    actual = _parse_output(stdout, expected)
    rtol, atol = _tolerances(expected.dtype)
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    record_property("max_abs_diff", float(diff.max(initial=0)))
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    assert re.search(r"^OUTPUT_STABLE: 1$", stdout, re.MULTILINE), "repeated invokes changed the output"
