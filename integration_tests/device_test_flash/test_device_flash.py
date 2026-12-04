"""Flash test in xsim: a model whose weights come from (simulated) QSPI flash must give
the same output as the host interpreter, on seeded random inputs. Also reports the
model invoke time. The app is built once (conftest.py), then runs once per seed.

Run with the target's tools loaded (15.3.1 for XS3, slipgate for VX4):

    pytest integration_tests/device_test_flash --hw-target XK-EVK-XU316 -n auto
    pytest integration_tests/device_test_flash --hw-target XK-EVK-XU416 -n auto
"""

import re
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pytest
from xmos_ai_tools import xformer as xf
from xmos_ai_tools.xinterpreters import TFLMHostInterpreter

cwd = Path(__file__).resolve().parent
MODEL = cwd.parents[1] / "examples/app_flash_single_model/vww_quant.tflite"
XE = cwd / "bin/test_flash.xe"
REFERENCE_CLOCK_HZ = 100_000_000  # get_reference_time() rate on XS3 and VX4

N_SEEDS = 8
XSIM_TIMEOUT_S = 600  # one xsim run; guards against a hang

# Command templates, formatted with the paths below
CMAKE_CONFIGURE = "cmake -G 'Unix Makefiles' -B {build_dir} -DAPP_HW_TARGET={hw_target} -DMODEL_DIR={model_dir}"
CMAKE_BUILD = "cmake --build {build_dir}"
XSIM = "xsim --plugin QSPI.so '{plugin_args} XS1_PORT_1B XS1_PORT_1C XS1_PORT_4B' --args {xe} {input}"

# QSPI flash plugin arguments per target. The 15.3.1 plugin takes the image through an
# XML file and has no SFDP table (the XS3 app describes the flash instead).
QSPI_PLUGIN_ARGS = {
    "XK-EVK-XU316": "-xml {xml}",
    "XK-EVK-XU416": "-sfdp -name {image}",
}
QSPI_XML = '<SPIFlash size="0x400000" addressBytes="3"><Load name="{image}"/></SPIFlash>\n'


def _run(template, timeout=None, **paths):
    """Format a command template with paths, run it in this folder, return its stdout."""
    command = shlex.split(template.format(**paths))
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def build_dir(hw_target):
    """Folder for the model, flash image and app build of one target."""
    return cwd / "build" / hw_target


def _export(build, hw_target):
    """Convert the model with its weights in a flash image (VX4A for XU416)."""
    model, params, image = build / "model.tflite", build / "model.params", build / "flash.bin"
    options = [("xcore-weights-file", params)]
    if hw_target == "XK-EVK-XU416":
        options.append(("xcore-target-arch", "VX4A"))
    xf.convert(MODEL, model, options)
    xf.generate_flash(output_file=image, model_files=[model], param_files=[params])


def prepare(hw_target):
    """Export the model, build the app and write the QSPI plugin XML (once per session)."""
    build = build_dir(hw_target)
    build.mkdir(parents=True, exist_ok=True)
    _export(build, hw_target)
    _run(CMAKE_CONFIGURE, build_dir=build / "cmake", hw_target=hw_target, model_dir=build.relative_to(cwd))
    _run(CMAKE_BUILD, build_dir=build / "cmake")
    (build / "qspi.xml").write_text(QSPI_XML.format(image=build / "flash.bin"))


def _random_input(model, seed):
    """Seeded random int8 input with the model's input shape."""
    interpreter = TFLMHostInterpreter()
    interpreter.set_model(model_path=str(model))
    shape = interpreter.get_input_details()[0]["shape"]
    interpreter.close()
    return np.random.default_rng(seed).integers(-128, 127, size=shape, dtype=np.int8, endpoint=True)


def _host_output(build, inputs):
    """Expected output: the host interpreter on the same model, params and input."""
    interpreter = TFLMHostInterpreter()
    interpreter.set_model(model_path=str(build / "model.tflite"), params_path=str(build / "model.params"))
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], inputs)
    interpreter.invoke()
    output = interpreter.get_tensor(interpreter.get_output_details()[0]["index"]).flatten()
    interpreter.close()
    return output


def _xsim_stdout(build, hw_target, input_file):
    """Run the app in xsim on input_file, with the flash plugin holding the image."""
    plugin_args = QSPI_PLUGIN_ARGS[hw_target].format(xml=build / "qspi.xml", image=build / "flash.bin")
    return _run(XSIM, timeout=XSIM_TIMEOUT_S, plugin_args=plugin_args, xe=XE, input=input_file)


def _parse_output(stdout):
    """Output bytes from the app's OUTPUT line."""
    return np.array(re.search(r"OUTPUT:([-\d ]*)", stdout).group(1).split(), dtype=np.int8)


def _parse_invoke_ms(stdout):
    """Invoke time in ms from the app's INVOKE_TICKS line."""
    ticks = int(re.search(r"INVOKE_TICKS: (\d+)", stdout).group(1))
    return ticks * 1000 / REFERENCE_CLOCK_HZ


@pytest.mark.parametrize("seed", range(N_SEEDS))
def test_flash_model(seed, request, record_property):
    hw_target = request.config.getoption("hw_target")
    build = build_dir(hw_target)
    input_file = build / f"input_{seed}.bin"

    inputs = _random_input(build / "model.tflite", seed)
    inputs.tofile(input_file)
    stdout = _xsim_stdout(build, hw_target, input_file)

    record_property("invoke_ms", _parse_invoke_ms(stdout))
    np.testing.assert_array_equal(_parse_output(stdout), _host_output(build, inputs))
