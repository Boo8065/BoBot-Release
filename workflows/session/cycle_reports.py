"""Screenshots and text reports saved when a cycle step cannot be verified."""

import logging
from datetime import datetime
from pathlib import Path

from core.screenshot.screenshot_capture import save_screenshot_diagnostic


def save_resource_check_report(
    *, frame, hud, completion, checkpoint, attempt, recovery_action,
    account_id, worker_number, screenshots_dir, save_frame,
):
    """Save the exact resource-check frame and an account-tagged report."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    account_label = "".join(
        char for char in str(account_id or "unknown_account")
        if char.isalnum() or char in "_-"
    ) or "unknown_account"
    worker_label = f"worker_{worker_number or 'unknown'}"
    folder = Path(screenshots_dir) / "resource_check_failures"
    base = folder / f"{checkpoint}_{account_label}_{timestamp}"
    image_path = base.with_suffix(".png")
    text_path = base.with_suffix(".txt")
    reason = (
        "Home Village resource fullness could not be verified: "
        + completion.reason
    )

    screenshot_saved = False
    try:
        saved_path = save_frame(frame, image_path, reason=reason)
        screenshot_saved = True
        image_path = Path(saved_path)
    except Exception:
        logging.exception(
            "[CYCLE RESOURCE CHECK] Could not save diagnostic screenshot."
        )

    lines = [
        "BoBot Home Village resource check failure",
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"Worker: {worker_label}",
        f"Account: {account_label}",
        f"Checkpoint: {checkpoint}",
        f"Check attempt: {attempt}/2",
        f"Recovery action: {recovery_action}",
        f"Reason: {completion.reason}",
        f"All resources full: {completion.all_full}",
        f"Reliable decision: {completion.reliable}",
        "Resource readings:",
    ]
    for name, reading in getattr(hud, "resources", {}).items():
        bar = getattr(reading, "bar", None)
        lines.append(
            f"  {name}: status={getattr(bar, 'status', None)} "
            f"fill_ratio={getattr(bar, 'fill_ratio', None)} "
            f"confidence={getattr(bar, 'confidence', None)} "
            f"reason={getattr(bar, 'reason', '')}"
        )
    lines.extend((
        f"Screenshot saved: {screenshot_saved}",
        f"Screenshot path: {image_path}",
    ))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logging.warning(
            "[CYCLE RESOURCE CHECK] Saved failure report: %s", text_path,
        )
    except Exception:
        logging.exception(
            "[CYCLE RESOURCE CHECK] Could not save diagnostic report."
        )
    return image_path, text_path


def save_builder_return_report(
    builder_result, *, account_id, worker_number, screenshots_dir, capture_frame,
):
    """Save the failed Builder Base return frame and a same-name report."""
    account_id = str(account_id or "unknown")
    safe_account = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in account_id
    )
    worker_id = str(worker_number or "1")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = (
        Path(screenshots_dir) / "errors"
        / f"builder_base_return_worker_{worker_id}_{safe_account}_{timestamp}.png"
    )
    report_path = image_path.with_suffix(".txt")
    screenshot_note = "not saved"
    try:
        frame = capture_frame("builder_base_return_error", timeout_seconds=5)
        save_screenshot_diagnostic(frame, image_path)
        screenshot_note = str(image_path)
        logging.error("[BB RETURN] Saved failed return screenshot to %s", image_path)
    except Exception as exc:
        screenshot_note = f"capture/save failed: {type(exc).__name__}: {exc}"
        logging.exception("[BB RETURN] Could not save failed return screenshot.")

    report = (
        f"Worker: {worker_id}\n"
        f"Account slot: {account_id}\n"
        "Failure stage: Builder Base return to Home Village\n"
        f"Verified attacks: {builder_result.attacks_completed}/"
        f"{builder_result.attack_target}\n"
        f"Attempts used: {builder_result.attacks_used}/"
        f"{builder_result.attack_target}\n"
        f"Status: {builder_result.status}\n"
        f"Reason: {builder_result.reason}\n"
        f"Screenshot: {screenshot_note}\n"
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}\n"
    )
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
        logging.error("[BB RETURN] Saved failure report to %s", report_path)
    except OSError:
        logging.exception("[BB RETURN] Could not save failed return report.")
