import test_device_flash as flash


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


def pytest_configure(config):
    """Build once, on the controller only (before any xdist worker starts)."""
    if not hasattr(config, "workerinput"):
        flash.prepare(config.getoption("hw_target"))
