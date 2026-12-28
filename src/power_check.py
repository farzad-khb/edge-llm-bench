"""Check that the machine is on the expected power source before a run."""

import glob
import platform
import subprocess


class PowerSourceMismatch(RuntimeError):
    pass


def _linux_power_state() -> tuple[bool, str]:
    on_ac = None
    detail_parts = []
    ac_paths = sorted(glob.glob("/sys/class/power_supply/AC*/online")) + \
        sorted(glob.glob("/sys/class/power_supply/ADP*/online"))
    for ac_path in ac_paths:
        try:
            with open(ac_path) as f:
                online = f.read().strip() == "1"
        except OSError:
            continue
        on_ac = online if on_ac is None else (on_ac or online)
        detail_parts.append(f"{ac_path}={'1' if online else '0'}")

    for status_path in sorted(glob.glob("/sys/class/power_supply/BAT*/status")):
        try:
            with open(status_path) as f:
                detail_parts.append(f"{status_path}={f.read().strip()}")
        except OSError:
            continue

    if on_ac is None:
        raise PowerSourceMismatch(
            "Could not read any /sys/class/power_supply/AC*/online (or "
            "ADP*/online) file - no AC/adapter power-supply node found on "
            "this machine. Pass --skip-power-check if this machine genuinely "
            "has no such node (verify the real power state by hand first)."
        )
    return on_ac, ", ".join(detail_parts)


def _macos_power_state() -> tuple[bool, str]:
    result = subprocess.run(
        ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5,
    )
    output = result.stdout.strip()
    first_line = output.splitlines()[0] if output else ""
    on_ac = "AC Power" in first_line
    return on_ac, output.replace("\n", " | ")


def check_power_source(expected: str) -> None:
    system = platform.system()
    if system == "Linux":
        on_ac, detail = _linux_power_state()
    elif system == "Darwin":
        on_ac, detail = _macos_power_state()
    else:
        raise PowerSourceMismatch(
            f"No power-source check implemented for platform={system!r} - "
            "pass --skip-power-check to bypass (verify the real power state "
            "by hand first)."
        )

    expected_on_ac = expected == "ac"
    if on_ac != expected_on_ac:
        actual = "ac" if on_ac else "battery"
        raise PowerSourceMismatch(
            f"--power-source={expected!r} but this machine is actually on "
            f"{actual!r} power ({detail}). Refusing to start a run that "
            f"would be mislabeled - plug in/unplug first, or pass "
            f"--skip-power-check if this check is wrong for your setup."
        )
