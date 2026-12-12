import logging
import subprocess
from pathlib import Path
from core.device.device_safety import require_device_interaction_enabled
from core.device.emulator_discovery import is_local_emulator_serial

PROJECT = Path(__file__).resolve().parents[2]
ADB = PROJECT / "dependencies" / "platform-tools" / "adb.exe"
DEVICE = "emulator-5554"


def _send_vertical_pinch_zoom_out(*, center_x, center_y, start_gap, end_gap, device_id):
    """Send exactly one vertical pinch-in through the installed adb-multitouch JAR."""
    require_device_interaction_enabled("pinch gesture")
    if not is_local_emulator_serial(device_id):
        raise RuntimeError(f"Refusing unexpected device target: {device_id}")

    # Coordinates are in the 1600x900 display's input coordinate space.
    # Wait policy: gesture duration 800 ms; subprocess timeout 5 seconds.
    # Expected result: one pinch-in accepted by Android's input injection API.
    # Recovery: raise on timeout/error; stop startup without retry or fallback.
    command = [
        str(ADB), "-s", device_id, "shell",
        "CLASSPATH=/data/local/tmp/mt.jar app_process /system/bin "
        f"com.nowjordanhappy.mt.MultiTouch pinch {center_x} {center_y} "
        f"{start_gap} {end_gap} 30 800"
    ]
    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            f"adb-multitouch pinch failed (exit={result.returncode}): {detail}"
        )

    # Exit code 0 means the injection command succeeded; zoom level is not verified.
    logging.info("[ZOOM] One centered pinch command returned exit code 0")
    return True


def send_centered_pinch_zoom_out(*, device_id=DEVICE):
    """Send the existing Home Village vertical zoom-out pinch."""
    return _send_vertical_pinch_zoom_out(
        center_x=800, center_y=450, start_gap=600, end_gap=120, device_id=device_id,
    )


def send_builder_base_phase1_pinch_zoom_out(*, device_id=DEVICE):
    """Pinch vertically within the Builder Base battlefield, clear of the troop bar."""
    # y=160/640 keeps both starting fingers above the Phase 1 troop bar (y≈730+).
    # They converge to y=340/460 around the battlefield center.
    return _send_vertical_pinch_zoom_out(
        center_x=800, center_y=400, start_gap=480, end_gap=120, device_id=device_id,
    )


def send_centered_pinch_zoom_in(*, device_id=DEVICE):
    """Send exactly one centered pinch-out gesture to zoom the game view in."""
    require_device_interaction_enabled("pinch zoom-in gesture")
    if not is_local_emulator_serial(device_id):
        raise RuntimeError(f"Refusing unexpected device target: {device_id}")

    # Reverse the existing zoom-out gap: 120 -> 600.
    command = [
        str(ADB), "-s", device_id, "shell",
        "CLASSPATH=/data/local/tmp/mt.jar app_process /system/bin "
        "com.nowjordanhappy.mt.MultiTouch pinch 800 450 120 600 30 800"
    ]
    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(
            f"adb-multitouch zoom-in failed "
            f"(exit={result.returncode}): {detail}"
        )

    logging.info("[ZOOM] One centered pinch zoom-in command returned exit code 0")
    return True

