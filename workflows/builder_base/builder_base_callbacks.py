"""Production callback wiring for the Builder Base workflow."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

from vision.builder_base.builder_base_phase_detection import detect_builder_base_phase
from vision.builder_base.builder_base_phase_verification import (
    verify_builder_base_phase,
)
from workflows.builder_base.builder_base_attack_entry import enter_builder_base_battle
from attack.bb_attack.builder_base_deployment import deploy_builder_base_troops
from workflows.builder_base.builder_base_navigation import (
    detect_builder_base_home,
    navigate_to_builder_base,
    navigate_to_home_village,
)
from workflows.builder_base.builder_base_resources import (
    collect_and_check_builder_base_resources,
)
from workflows.builder_base.builder_base_return import (
    detect_builder_base_result,
    return_to_builder_home,
)
from workflows.builder_base.builder_base_runtime import (
    prepare_builder_base_phase2_camera,
    prepare_builder_base_phase1_camera,
    run_builder_base_attack_step,
    tap_builder_base_speed_up,
    wait_for_builder_base_next_stage,
)


@dataclass(frozen=True)
class BuilderBaseRuntimeCallbacks:
    """Device-backed adapters supplied to the Builder Base workflow."""

    navigate_to_builder_base: Callable[[], bool]
    attack_step: Callable[..., object]
    return_home_step: Callable[[], bool]
    resource_gate_step: Callable[[str], object]


def build_builder_base_runtime_callbacks(
    *,
    project_dir: str | Path,
    adb: Callable[..., object],
    capture_screenshot_frame: Callable[..., object],
    cancel_check: Callable[[], bool],
    zoom_out: Callable[[], object],
    phase1_zoom_out: Callable[[], object],
    sleep: Callable[[float], None] = time.sleep,
    logger: object = None,
    memu_return_boat_fallback: bool = False,
) -> BuilderBaseRuntimeCallbacks:
    """Bind production device and vision functions to workflow callbacks.

    This function wires integrations only. Workflow order and safety policy
    remain owned by ``run_builder_base_workflow`` and its callers.
    """
    root = Path(project_dir)
    log = logger if logger is not None else logging

    def capture(timeout: float):
        return capture_screenshot_frame(
            "builder_base", timeout_seconds=timeout
        )

    def tap(x: int, y: int):
        return adb("shell", "input", "tap", str(x), str(y))

    speed_up = partial(
        tap_builder_base_speed_up, project_dir=root, tap=tap,
        cancel_check=cancel_check, logger=log,
    )

    def navigate_into_builder_base() -> bool:
        result = navigate_to_builder_base(
            capture_frame_fn=capture,
            tap=tap,
            zoom_out=zoom_out,
            swipe_up=lambda: adb(
                "shell", "input", "swipe",
                "800", "600", "800", "80", "500",
                timeout=5,
            ),
            cancel_check=cancel_check,
            project_dir=root,
            sleep=sleep,
            logger=log,
        )
        return result.completed is True

    def prepare_phase1_camera():
        return prepare_builder_base_phase1_camera(
            zoom_out=phase1_zoom_out,
            cancel_check=cancel_check,
            sleep=sleep,
            logger=log,
        )

    def prepare_phase2_camera():
        return prepare_builder_base_phase2_camera(
            zoom_out=phase1_zoom_out,
            cancel_check=cancel_check,
            sleep=sleep,
            logger=log,
        )

    def wait_for_phase2():
        return wait_for_builder_base_next_stage(
            capture_frame_fn=capture,
            detect_phase=lambda frame: detect_builder_base_phase(
                frame, project_dir=root
            ),
            detect_result=lambda frame: detect_builder_base_result(
                frame, project_dir=root
            ),
            speed_up_fn=speed_up,
            cancel_check=cancel_check,
            sleep=sleep,
            logger=log,
        )

    def attack_step(attack_number: int, *, progress_callback):
        return run_builder_base_attack_step(
            attack_number,
            progress_callback=progress_callback,
            enter_battle=lambda: enter_builder_base_battle(
                capture_frame_fn=capture,
                tap=tap,
                project_dir=root,
                cancel_check=cancel_check,
                active_battle_timeout_seconds=60.0,
                sleep=sleep,
                logger=log,
            ),
            verify_phase=lambda: verify_builder_base_phase(
                capture,
                project_dir=root,
                cancel_check=cancel_check,
                on_log=log.info,
            ),
            prepare_phase1=prepare_phase1_camera,
            prepare_phase2=prepare_phase2_camera,
            deploy_troops=lambda phase: deploy_builder_base_troops(
                phase_verification=phase,
                capture_frame_fn=capture,
                tap=tap,
                use_random_drop_zones=True,
                cancel_check=cancel_check,
                sleep=sleep,
                logger=log,
            ),
            wait_for_phase2=wait_for_phase2,
            capture_frame_fn=capture,
            detect_result=lambda frame: detect_builder_base_result(
                frame, project_dir=root
            ),
            speed_up_fn=speed_up,
            return_to_builder_home=lambda: return_to_builder_home(
                capture_frame_fn=capture,
                tap=tap,
                detect_builder_base_home=lambda frame: detect_builder_base_home(
                    frame, project_dir=root
                ),
                cancel_check=cancel_check,
                sleep=sleep,
                logger=log,
            ),
            cancel_check=cancel_check,
            sleep=sleep,
        )

    def return_to_home_village() -> bool:
        result = navigate_to_home_village(
            capture_frame_fn=capture,
            tap=tap,
            zoom_out=zoom_out,
            adb_command=adb,
            cancel_check=cancel_check,
            project_dir=root,
            sleep=sleep,
            logger=log,
            memu_return_boat_fallback=memu_return_boat_fallback,
        )
        return result.completed is True

    def resource_gate(checkpoint: str):
        return collect_and_check_builder_base_resources(
            capture_frame_fn=capture,
            tap=tap,
            project_dir=root,
            checkpoint=checkpoint,
            cancel_check=cancel_check,
            logger=log,
        )

    return BuilderBaseRuntimeCallbacks(
        navigate_to_builder_base=navigate_into_builder_base,
        attack_step=attack_step,
        return_home_step=return_to_home_village,
        resource_gate_step=resource_gate,
    )
