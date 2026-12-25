"""Organise device_test_sim: command-line options, test case generation, report hooks.

Test cases come from test_sets.yaml (see test_parser.py); every option below narrows them down.
Examples, from the repository root:
    pytest integration_tests/device_test_sim/test_entry.py                      # all ci cases
    pytest integration_tests/device_test_sim/test_entry.py --arch-target XS3A --device-target xsim
    pytest integration_tests/device_test_sim/test_entry.py --input-mode random -k test_conv2d
    pytest integration_tests/device_test_sim/test_entry.py --tier disabled      # run the disabled cases
    pytest integration_tests/device_test_sim/test_entry.py --collect-only -q   # list cases only
"""

import shutil
from pathlib import Path

import pytest

import test_parser
import test_utilities

HERE = Path(__file__).resolve().parent
FILTERS = ("arch_target", "device_target", "thread_count", "input_mode")
results = {}


def pytest_addoption(parser):
    group = parser.getgroup("device_test_sim", "device_test_sim test selection")
    group.addoption("--test-sets-file", type=Path, default=HERE / "test_sets.yaml",
                    help="test settings file (default: test_sets.yaml next to this conftest)")
    group.addoption("--test-set", default="All",
                    help="test_set names to run, comma-separated (default: All)")
    group.addoption("--tier", default="ci",
                    help=f"{', '.join(test_parser.TIERS)}, comma-separated, or All; each tier is a "
                         "separate set of cases (default: ci)")
    for key in FILTERS:
        allowed = ", ".join(str(v) for v in test_parser.MATRIX[key])
        group.addoption(f"--{key.replace('_', '-')}", default="All",
                        help=f"{allowed}, comma-separated, or All (default: All)")
    group.addoption("--demo", action="store_true",
                    help="print example commands for common local runs, then exit")


def demo_text(config):
    """Quick reference printed by --demo. Values come from test_parser and test_sets.yaml."""
    test = "pytest integration_tests/device_test_sim/test_entry.py"
    values = {key: ", ".join(str(v) for v in test_parser.MATRIX[key]) for key in FILTERS}
    try:
        cases = test_parser.load_cases(config.getoption("test_sets_file"))
        sets = {}
        for case in cases:
            sets.setdefault(case.test_set, set()).add(case.tier)
        sets_line = "; ".join(f"{name} ({', '.join(sorted(tiers))})" for name, tiers in sets.items())
        # A real case, so that the example commands keep working when the test sets change.
        wanted = ("ci", "XS3A", "xsim")
        example = next((c for c in cases if (c.tier, c.arch_target, c.device_target) == wanted),
                       cases[0])
        example_id, example_set = example.id, example.test_set
    except test_parser.TestSetError as error:
        sets_line = f"cannot read test_sets.yaml: {error}"
        example_id, example_set = "<test ID>", "<test set>"
    return f"""
device_test_sim quick reference (run from the repository root)

  List cases only (add to any command below)
    {test} --collect-only -q

  Smallest useful check: one target, one thread count, one input mode
    {test} --arch-target XS3A --device-target xsim --thread-count 5 --input-mode random

  Fast host-only check, no toolchain needed (TFLite reference, both architectures)
    {test} --device-target ref --thread-count 5 --input-mode random

  One model (-k matches any part of the test ID), with live output (-s)
    {test} --arch-target XS3A --device-target xsim --thread-count 5 --input-mode random -k avgpool -s

  One exact case, e.g. copied from a Jenkins report
    pytest "integration_tests/device_test_sim/test_entry.py::test_pipeline[{example_id}]"

  One test set, the way Jenkins runs each stage (see Jenkinsfile for its test sets)
    {test} --tier ci --test-set {example_set} --device-target xsim

  Run the disabled cases (expected to fail), or another tier
    {test} --tier disabled
    {test} --tier ci,disabled        (or All; nightly and weekly once a test set uses them)

  Run in parallel / your own settings file
    {test} --device-target ref -n auto
    {test} --test-sets-file my_test_sets.yaml

Options and values (each takes one value, a comma-separated list, or All; default All)
  --arch-target     {values['arch_target']}
  --device-target   {values['device_target']}   (board has no runner yet)
  --thread-count    {values['thread_count']}
  --input-mode      {values['input_mode']}
  --tier            {', '.join(test_parser.TIERS)}   (default ci)
  --test-set        {sets_line}

Toolchain: xsim cases need the toolchain of their architecture in the shell environment,
e.g. source <XTC>/SetEnv for XS3A, or the VX4 tools' SetEnv for VX4B.
Report: integration_tests/device_test_sim/model_errors_<selection>.csv
"""


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    if config.getoption("demo"):
        print(demo_text(config))
        return 0


def selected_cases(config):
    if not hasattr(config, "_device_sim_cases"):
        try:
            cases = test_parser.load_cases(config.getoption("test_sets_file"))
            config._device_sim_cases = test_parser.select_cases(
                cases,
                tier=config.getoption("tier"),
                test_set=config.getoption("test_set"),
                **{key: config.getoption(key) for key in FILTERS},
            )
        except test_parser.TestSetError as error:
            raise pytest.UsageError(f"test_sets.yaml: {error}") from None
        if not config._device_sim_cases:
            raise pytest.UsageError("no test case in test_sets.yaml matches the given options")
    return config._device_sim_cases


def pytest_configure(config):
    # Validate test_sets.yaml and the options before collection: errors print as one line.
    selected_cases(config)


def pytest_generate_tests(metafunc):
    if "case" not in metafunc.fixturenames:
        return
    params = []
    for case in selected_cases(metafunc.config):
        marks = []
        if case.device_target == "board":
            marks.append(pytest.mark.skip(reason="device_target board has no runner yet"))
        params.append(pytest.param(case, id=case.id, marks=marks))
    metafunc.parametrize("case", params)


def pytest_itemcollected(item):
    # Report columns, set at collection so skipped cases are described too.
    case = getattr(item, "callspec", None) and item.callspec.params.get("case")
    if case:
        item.user_properties += [
            ("test_set", case.test_set),
            ("model", case.model_name),
            ("arch_target", case.arch_target),
            ("device_target", case.device_target),
            ("thread_count", case.thread_count),
            ("input_mode", case.input_mode),
        ]


# ---------------------------------------------------------------- report


def report_path(config):
    """model_errors_<selection>.csv, e.g. model_errors_ci_XS3A_xsim_tc5.csv."""
    parts = [config.getoption("test_set"), config.getoption("tier"),
             *(config.getoption(key) for key in FILTERS)]
    if config.getoption("thread_count") != "All":
        parts[-2] = "tc" + parts[-2]
    tag = "_".join(str(p).replace(",", "+") for p in parts if str(p) != "All")
    return HERE / f"model_errors_{tag}.csv"


def pytest_sessionstart(session):
    results.clear()
    if hasattr(session.config, "workerinput"):
        return
    # Start every run from scratch: shared builds (test_utilities.prepare_model) are reused only
    # within one run.
    build_dir = HERE / "build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    for shared_bin in (HERE / "bin").glob("shared_*"):
        shutil.rmtree(shared_bin)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(call):
    report = yield
    if call.excinfo:
        output = getattr(call.excinfo.value, "stdout", None)
        if output:
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            report.user_properties.append(("error", output.strip()))
    return report


def pytest_runtest_logreport(report):
    properties = dict(report.user_properties)
    row = results.setdefault(report.nodeid, {})
    row.update(properties)
    row.setdefault("model", report.nodeid)
    row.setdefault("status", report.outcome)
    if report.when == "call" or report.failed or report.skipped:
        row["status"] = report.outcome
    if report.failed:
        row["error"] = properties.get("error") or str(report.longrepr).splitlines()[-1]


def pytest_sessionfinish(session, exitstatus):
    # Only the main pytest process writes the combined report.
    if hasattr(session.config, "workerinput") or not results:
        return
    test_utilities.write_report(results, report_path(session.config))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if not results:
        return
    terminalreporter.write_sep("-", "Model differences")
    for line in test_utilities.summary_lines(results):
        terminalreporter.write_line(line)
    terminalreporter.write_line(f"Model difference report: {report_path(config)}")
    terminalreporter.write_line(f"Work directories (until next run): {HERE / 'build'}")
