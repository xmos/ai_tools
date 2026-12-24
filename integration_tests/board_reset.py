"""Reset the XCORE-AI-EXPLORER boards used by the device tests.

`xtagctl reset_all` alone can leave a server unusable for every later build:

- It power-cycles each board with uhubctl. If the build is aborted in between,
  the USB port stays off. The debugger is then invisible, so the next
  `reset_all` skips it and still reports success.
- uhubctl has no permission for the kernel's port switch, so Linux is not told
  that the board went away. If test firmware was running, its USB device stays
  listed but is dead, and IOServer may connect to it instead of the real one.
"""

import os
import re
import shutil
import signal
import subprocess
import time

import usb.core

## USB device identifiers for the XCORE-AI-EXPLORER boards and related components
XMOS_VID = 0x20B1
IO_SERVER_PID = 0xA15E
XTAG4_PID = 0xF7D5


def _run_unabortable(cmd):
    """Run cmd to its end even if Jenkins aborts the build meanwhile."""
    # Jenkins finds the processes to kill by these variables
    cookies = ("JENKINS_SERVER_COOKIE", "JENKINS_NODE_COOKIE")
    env = {k: v for k, v in os.environ.items() if k not in cookies}
    subprocess.run(
        cmd,
        check=True,
        env=env,
        start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_IGN),
    )


def _power_on_ports():
    """Switch on the USB ports that an interrupted reset left off."""
    if not shutil.which("uhubctl"):
        return
    status = subprocess.run(["uhubctl"], capture_output=True, text=True).stdout
    hub = None
    switched = False
    for line in status.splitlines():
        if match := re.match(r"Current status for hub (\S+)", line):
            hub = match[1]
        elif match := re.match(r"\s+Port (\d+): \w+ off", line):
            print(f"USB port {match[1]} of hub {hub} is off, switching it on")
            _run_unabortable(["uhubctl", "-a", "on", "-l", hub, "-p", match[1]])
            switched = True
    if switched:
        time.sleep(3)  # let the debuggers come back


def _find_all(pid):
    return list(usb.core.find(find_all=True, idVendor=XMOS_VID, idProduct=pid))


def _remove_dead_io_servers():
    """After a reset no firmware runs, so any IO server still listed is dead."""
    for dev in _find_all(IO_SERVER_PID):
        try:
            dev.reset()
        except usb.core.USBError:
            pass  # expected: Linux notices that the device is gone and removes it
    time.sleep(0.5)
    assert not _find_all(IO_SERVER_PID), "a dead IO server USB device is still listed"


def reset_boards():
    _power_on_ports()
    _run_unabortable(["xtagctl", "reset_all", "XCORE-AI-EXPLORER"])
    _remove_dead_io_servers()
    assert _find_all(XTAG4_PID), "no XTAG debugger found, check the USB ports"
