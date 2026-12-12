"""List online Android emulator serials without sending device commands."""

import re
import subprocess


def is_local_emulator_serial(serial):
    return bool(
        re.fullmatch(r"emulator-[0-9]+", serial)
        or (
            re.fullmatch(r"127\.0\.0\.1:[0-9]{1,5}", serial)
            and 0 < int(serial.rsplit(":", 1)[1]) <= 65535
        )
    )


def list_connected_emulators(adb_path):
    try:
        result = subprocess.run(
            [str(adb_path), "devices"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=True,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        raise RuntimeError("ADB did not return a device list.") from exc
    serials = set()
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[1] == "device" and is_local_emulator_serial(fields[0]):
            serials.add(fields[0])
    return tuple(sorted(serials, key=lambda serial: int(re.split(r"[-:]", serial)[-1])))
