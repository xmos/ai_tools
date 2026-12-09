import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pytest

import test_device_flash as flash

REPORT_DIR = Path(__file__).resolve().parent
FIELDS = ("model", "seed", "hw_target", "run_on", "status", "init_ms", "invoke_ms",
          "repeat_invoke_ms", "max_abs_diff", "flash_bytes", "error")
results = {}


def pytest_addoption(parser):
    try:
        parser.addoption(
            "--hw-target",
            default="XK-EVK-XU316",
            choices=("XK-EVK-XU316", "XK-EVK-XU416"),
            help="Target to build and simulate",
        )
    except ValueError:
        pass  # already added by device_test_sim/conftest.py in the same session
    parser.addoption("--run-on", default="xsim", choices=("xsim", "hw"), help="Run in xsim or on a board")
    parser.addoption("--extra-flags", default="", help="Extra app compiler flags, e.g. -DFAST_FLASH_BOOST_SCLK_HZ=100000000")
    parser.addoption("--adapter-id", default=None, help="xTAG serial of the board (see xrun -l); needed with --run-on hw")


def _models(config):
    return flash.load_models(config.getoption("hw_target"))


def pytest_configure(config):
    """Build once, on the controller only (before any xdist worker starts)."""
    if hasattr(config, "workerinput"):
        return
    if config.getoption("run_on") == "hw" and config.getoption("adapter_id") is None:
        raise pytest.UsageError("--run-on hw needs --adapter-id (see xrun -l)")
    flash.EXTRA_FLAGS = config.getoption("extra_flags")
    if not config.getoption("collectonly"):
        flash.build_all(_models(config))


def pytest_generate_tests(metafunc):
    """One test per (model, seed); xsim runs fewer seeds of heavy models."""
    if "model" not in metafunc.fixturenames:
        return
    on_xsim = metafunc.config.getoption("run_on") == "xsim"
    cases = [
        pytest.param(model, seed, id=f"{model.name}-{seed}")
        for model in _models(metafunc.config)
        for seed in range(model.xsim_seeds if on_xsim else model.seeds)
    ]
    metafunc.parametrize(("model", "seed"), cases)


def pytest_runtest_logreport(report):
    props = dict(report.user_properties)
    row = results.setdefault(report.nodeid, {"model": report.nodeid})
    row.update(props)
    if report.when == "call" or report.outcome != "passed":
        row["status"] = report.outcome
    if report.failed:
        row["error"] = str(report.longrepr).strip().splitlines()[-1][:300]
    elif report.skipped and isinstance(report.longrepr, tuple):
        row["error"] = report.longrepr[2][:300]


def _report_path(config):
    target = flash.TARGET_SHORT[config.getoption("hw_target")]
    return REPORT_DIR / f"flash_timings_{target}_{config.getoption('run_on')}.csv"


def pytest_sessionfinish(session, exitstatus):
    if hasattr(session.config, "workerinput") or session.config.getoption("collectonly"):
        return  # only the controller writes the combined report, after a real run
    for row in results.values():
        row["hw_target"] = session.config.getoption("hw_target")
        row["run_on"] = session.config.getoption("run_on")
    with _report_path(session.config).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(results.values(), key=lambda r: (str(r["model"]), r.get("seed", 0))))


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """Per-model status and mean times."""
    by_model = defaultdict(list)
    for row in results.values():
        by_model[row["model"]].append(row)
    terminalreporter.write_sep("-", f"Flash timings ({config.getoption('hw_target')}, {config.getoption('run_on')})")
    terminalreporter.write_line(f"{'model':<28} {'pass':>6} {'init ms':>9} {'invoke ms':>10} {'warm ms':>9} {'flash KB':>9}")
    for name, rows in sorted(by_model.items(), key=lambda kv: str(kv[0])):
        passed = sum(r.get("status") == "passed" for r in rows)
        timed = [r for r in rows if "invoke_ms" in r]

        def avg(key):
            return f"{mean(float(r[key]) for r in timed):.3f}" if timed else "-"

        kb = f"{int(timed[0]['flash_bytes']) / 1024:.0f}" if timed else "-"
        terminalreporter.write_line(
            f"{str(name):<28} {passed:>2}/{len(rows):<3} {avg('init_ms'):>9} {avg('invoke_ms'):>10} "
            f"{avg('repeat_invoke_ms'):>9} {kb:>9}")
        notes = {r["error"] for r in rows if r.get("error")}
        for note in notes:
            terminalreporter.write_line(f"    {note}")
    terminalreporter.write_line(f"Report: {_report_path(config)}")
