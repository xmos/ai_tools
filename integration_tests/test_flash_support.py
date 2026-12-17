# Copyright 2026 XMOS LIMITED.
# This Software is subject to the terms of the XMOS Public Licence: Version 1.

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

TESTS = Path(__file__).resolve().parent


@pytest.fixture
def flash_suite(pytester):
    for relative in (
        "conftest.py",
        "device_test_flash/conftest.py",
        "device_test_flash/test_device_flash.py",
        "device_test_flash/models.yaml",
        "device_test_sim/conftest.py",
    ):
        destination = pytester.path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(TESTS / relative, destination)
    (pytester.path / "device_test_sim/test_sim.py").write_text(
        "def test_sim():\n    pass\n"
    )
    return pytester


@pytest.mark.parametrize("target", ["XK-EVK-XU316", "REF-VX4"])
@pytest.mark.parametrize("flash_first", [True, False])
def test_shared_target_collection(flash_suite, target, flash_first):
    suites = ["device_test_flash", "device_test_sim"]
    if not flash_first:
        suites.reverse()
    result = flash_suite.runpytest_subprocess(
        *suites, "--collect-only", "-q", "--hw-target", target
    )
    assert result.ret == pytest.ExitCode.OK


@pytest.mark.parametrize(
    "workers",
    [
        ("-n", "1"),
        ("-n", "auto"),
        ("-n", "logical"),
        ("--dist", "load", "--tx", "popen"),
    ],
)
def test_hardware_rejects_xdist(flash_suite, workers):
    result = flash_suite.runpytest_subprocess(
        "device_test_flash",
        "--collect-only",
        "--run-on",
        "hw",
        "--adapter-id",
        "test-adapter",
        *workers,
    )
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*hardware*xdist*"])


@pytest.mark.parametrize("run_on,workers", [("hw", "0"), ("xsim", "2")])
def test_serial_hardware_and_parallel_simulation_are_allowed(
    flash_suite, run_on, workers
):
    result = flash_suite.runpytest_subprocess(
        "device_test_flash",
        "--collect-only",
        "--run-on",
        run_on,
        "--adapter-id",
        "test-adapter",
        "-n",
        workers,
    )
    assert result.ret == pytest.ExitCode.OK


def test_export_preserves_failure_diagnostics(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "flash_test_support", TESTS / "device_test_flash/test_device_flash.py"
    )
    flash = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flash)
    model = flash.Model({"model": "unused.tflite"}, "XK-EVK-XU316")
    model.dir = tmp_path

    def fail_conversion(*args):
        print("actual compiler failure")
        print("additional stderr details", file=sys.stderr)

    monkeypatch.setattr(flash.xf, "convert", fail_conversion)
    monkeypatch.setattr(flash.xf, "__compilation_stderr", "stale diagnostics")
    assert flash._export(model) is False
    error = model.file(flash.BUILD_ERROR).read_text()
    assert "actual compiler failure" in error
    assert "additional stderr details" in error
    assert "stale diagnostics" not in error


def test_yolo_argmax_handles_minimum_scores_and_ties(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("native C++ compiler required")
    source = (
        TESTS.parent / "examples/app_yolov8_classification/src/main.cpp"
    ).read_text()
    function = re.search(
        r"static int top_class\(\) \{.*?\n\}", source, re.DOTALL
    ).group()
    harness = tmp_path / "argmax.cpp"
    harness.write_text(
        "#include <cassert>\n"
        "#include <cstdint>\n"
        "static int8_t scores[] = {-128, -128, -128};\n"
        "struct Tensor { struct { int8_t *int8; } data; };\n"
        "static Tensor output = {{scores}};\n"
        "static Tensor *model_output(int) { return &output; }\n"
        "static int model_output_size(int) { return 3; }\n"
        + function
        + "\nint main() {\n"
        "  assert(top_class() == 0);\n"
        "  scores[2] = 127;\n"
        "  assert(top_class() == 2);\n"
        "  scores[0] = 127;\n"
        "  assert(top_class() == 0);\n"
        "}\n"
    )
    binary = tmp_path / "argmax"
    subprocess.run(
        [
            compiler,
            "-std=c++11",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(harness),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(binary)], check=True, capture_output=True, text=True)
