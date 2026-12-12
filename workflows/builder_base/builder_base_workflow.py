"""Independent Builder Base visit orchestration and progress tracking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from core.runtime.lifecycle import WorkflowCancelled
from core.state.state_models import MAX_CYCLE_ATTACKS, MIN_CYCLE_ATTACKS


@dataclass(frozen=True)
class BuilderBaseAttackResult:
    """Outcome of one fully orchestrated Builder Base attack."""

    battle_entered: bool
    result_verified: bool
    phase: str | None
    stage: str
    indeterminate: bool = False
    reason: str = ""


@dataclass(frozen=True)
class BuilderBaseWorkflowResult:
    """Final outcome of one independent Builder Base visit."""

    completed: bool
    safety_stopped: bool
    status: str
    attacks_completed: int
    attack_target: int
    returned_home: bool
    reason: str
    attacks_used: int = 0
    resources_full: bool = False


def run_builder_base_workflow(
    *,
    account_state: dict,
    save_account_state: Callable[[dict], object],
    navigate_to_builder_base: Callable[[], bool],
    attack_step: Callable[..., BuilderBaseAttackResult],
    return_home_step: Callable[[], bool],
    resource_gate_step: Callable[[str], object] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    logger=None,
    attack_target: int | None = None,
    attacks_enabled: bool = True,
) -> BuilderBaseWorkflowResult:
    """Run a fixed, independently tracked Builder Base visit.

    Navigation, attack execution, phase deployment, and return-home
    verification are injected. An optional resource gate can collect and read
    Builder Base resources before the first attack and after each verified
    result; it can end the cycle early when both storages are full.
    No device commands are issued here.

    Resumed visits first re-verify Builder Base home. Any attack that entered
    battle is counted as used even if its result was not verified, so that
    attempt is not replayed and remaining cycle slots can continue.
    """

    log = logger or logging.getLogger(__name__)

    if not isinstance(account_state, dict):
        raise TypeError("account_state must be a dictionary")

    if not callable(save_account_state):
        raise TypeError("save_account_state must be callable")

    if not callable(navigate_to_builder_base):
        raise TypeError("navigate_to_builder_base must be callable")

    if not callable(attack_step):
        raise TypeError("attack_step must be callable")

    if not callable(return_home_step):
        raise TypeError("return_home_step must be callable")

    if type(attacks_enabled) is not bool:
        raise TypeError("attacks_enabled must be a boolean")

    state = account_state.get("builder_base")
    if not isinstance(state, dict):
        raise ValueError("account_state has no valid builder_base state")

    if attack_target is None:
        attack_target = state.get("attack_target")
    if type(attack_target) is not int or not MIN_CYCLE_ATTACKS <= attack_target <= MAX_CYCLE_ATTACKS:
        raise ValueError("Builder Base attack_target must be between 1 and 5")
    if state.get("attack_target") != attack_target:
        raise ValueError("Builder Base attack target must match persisted progress")

    previous_status = state.get("status")
    cycle = account_state.get("cycle_progress", {})
    if (
        previous_status == "completed"
        and cycle.get("stage") == "builder_base"
        and cycle.get("status") in {"running", "interrupted"}
    ):
        verified = state.get("attacks_completed", 0)
        used = state.get("attacks_used", verified)
        log.info(
            "[BB] Visit already completed in this cycle, with Home Village verified. "
            "Verified=%d, used=%d/%d.",
            verified, used, attack_target,
        )
        return BuilderBaseWorkflowResult(
            completed=True,
            safety_stopped=False,
            status="completed",
            attacks_completed=verified,
            attack_target=attack_target,
            returned_home=True,
            reason="Saved Builder Base visit already completed with Home Village verified.",
            attacks_used=used,
        )

    resuming_visit = previous_status in {"running", "interrupted", "indeterminate", "failed"}
    state.setdefault("attacks_used", state.get("attacks_completed", 0))

    attacks_completed = state.get("attacks_completed", 0) if resuming_visit else 0
    attacks_used = state.get("attacks_used", 0) if resuming_visit else 0
    current_attack = attacks_used
    current_battle_entered = False
    returned_home = False

    def persist(
        *,
        status: str,
        stage: str | None,
        indeterminate: bool = False,
        ended: bool = False,
    ) -> None:
        state.update(
            {
                "attack_target": attack_target,
                "attacks_completed": attacks_completed,
                "attacks_used": attacks_used,
                "current_attack": current_attack,
                "status": status,
                "last_known_stage": stage,
                "indeterminate": indeterminate,
                "started_at": state.get("started_at") or (
                    datetime.now().isoformat(timespec="seconds")
                ),
                "ended_at": (
                    datetime.now().isoformat(timespec="seconds")
                    if ended else None
                ),
            }
        )
        save_account_state(account_state)

    def result(
        *,
        status: str,
        reason: str,
        safety_stopped: bool,
        indeterminate: bool = False,
        resources_full: bool = False,
    ) -> BuilderBaseWorkflowResult:
        persisted_status = "interrupted" if status == "failed" else status
        persisted_indeterminate = (
            indeterminate and persisted_status == "indeterminate"
        )
        persist(
            status=persisted_status,
            stage=state.get("last_known_stage"),
            indeterminate=persisted_indeterminate,
            ended=True,
        )
        return BuilderBaseWorkflowResult(
            completed=persisted_status == "completed",
            safety_stopped=safety_stopped,
            status=persisted_status,
            attacks_completed=attacks_completed,
            attack_target=attack_target,
            returned_home=returned_home,
            reason=reason,
            attacks_used=attacks_used,
            resources_full=resources_full,
        )

    def check_cancelled() -> None:
        if cancel_check is not None and cancel_check() is True:
            raise WorkflowCancelled(
                "Builder Base visit cancelled at a workflow boundary."
            )

    def apply_resource_gate(checkpoint: str):
        """Stop before another attack when both storages are full or unknown."""
        nonlocal returned_home
        if resource_gate_step is None:
            return None

        progress_callback(f"resource_check_{checkpoint}")
        gate = resource_gate_step(checkpoint)
        reliable = getattr(gate, "reliable", None)
        all_full = getattr(gate, "all_full", None)
        reason = getattr(gate, "reason", "Resource gate returned no reason.")

        if reliable is True and all_full is False:
            return None

        if reliable is True and all_full is True:
            if resuming_visit and attacks_used < attack_target:
                log.info(
                    "[BB] Storages are full, but the interrupted attack "
                    "cycle still has attempts to complete (%d/%d used).",
                    attacks_used,
                    attack_target,
                )
                return None
            stop_reason = (
                "Both Builder Base resource bars are full after "
                f"{checkpoint}; stopping the remaining attack cycle."
            )
            log.info("[BB] %s", stop_reason)
            progress_callback("resources_full")
            returned_home = return_home_step() is True
            if not returned_home:
                stop_reason += " Home Village return was not verified."
                return result(
                    status="failed",
                    reason=stop_reason,
                    safety_stopped=True,
                )
            return result(
                status="completed",
                reason=(
                    stop_reason + " Home Village confirmed; "
                    f"attacks completed={attacks_completed}/{attack_target}."
                ),
                safety_stopped=False,
                resources_full=True,
            )

        stop_reason = (
            "Builder Base resource fullness could not be decided reliably; "
            f"stopping before another attack. {reason}"
        )
        log.error("[BB] SAFETY STOP: %s", stop_reason)
        progress_callback("resource_check_unknown")
        returned_home = return_home_step() is True
        if not returned_home:
            stop_reason += " Home Village return was not verified."
        else:
            stop_reason += " Home Village confirmed."
        return result(
            status="failed",
            reason=stop_reason,
            safety_stopped=True,
        )

    def progress_callback(
        stage: str,
        *,
        battle_entered: bool = False,
        indeterminate: bool = False,
    ) -> None:
        nonlocal current_battle_entered
        nonlocal attacks_used

        if not isinstance(stage, str) or not stage.strip():
            raise ValueError("Builder Base progress stage must be non-empty")

        if type(battle_entered) is not bool:
            raise TypeError("battle_entered must be a boolean")

        if type(indeterminate) is not bool:
            raise TypeError("indeterminate must be a boolean")

        current_battle_entered = (
            current_battle_entered or battle_entered
        )
        if battle_entered:
            attacks_used = max(attacks_used, current_attack)

        persist(
            status="indeterminate" if indeterminate else "running",
            stage=stage,
            indeterminate=indeterminate,
        )

        log.info(
            "[BB] stage=%s attack=%d/%d battle_entered=%s",
            stage,
            current_attack,
            attack_target,
            current_battle_entered,
        )

    try:
        check_cancelled()

        # Resume saved progress only after navigation positively verifies the
        # Builder Base home screen. Fresh/safely completed visits start at 0.
        if not resuming_visit:
            state["started_at"] = datetime.now().isoformat(timespec="seconds")
            attacks_completed = 0
            attacks_used = 0
            current_attack = 0
        else:
            log.warning(
                "[BB] Resuming saved visit: verified=%d used=%d target=%d "
                "previous_status=%s.",
                attacks_completed, attacks_used, attack_target, previous_status,
            )

        persist(
            status="running",
            stage="navigation_start",
        )

        if resuming_visit:
            log.info(
                "[BB] Continuing Builder Base cycle: %d/%d attempts used.",
                attacks_used,
                attack_target,
            )
        else:
            log.info("[BB] Starting independent Builder Base visit: 0/%d.", attack_target)

        check_cancelled()

        navigation_verified = navigate_to_builder_base()
        if navigation_verified is not True:
            return result(
                status="failed",
                reason="Builder Base navigation was not positively verified.",
                safety_stopped=True,
            )

        progress_callback("builder_base_home_verified")

        gate_exit = apply_resource_gate("before_attack")
        if gate_exit is not None:
            return gate_exit

        if not attacks_enabled:
            check_cancelled()
            progress_callback("attacks_disabled_return_home")
            returned_home = return_home_step() is True
            if not returned_home:
                return result(
                    status="failed",
                    reason=(
                        "Builder Base visit was enabled and resources were "
                        "checked, but Home Village was not verified on return."
                    ),
                    safety_stopped=True,
                )
            return result(
                status="completed",
                reason=(
                    "Builder Base visit completed with attacks disabled; "
                    "resources checked and Home Village confirmed."
                ),
                safety_stopped=False,
            )

        for attack_number in range(attacks_used + 1, attack_target + 1):
            check_cancelled()

            current_attack = attack_number
            current_battle_entered = False

            progress_callback("attack_preparation")

            attack_result = attack_step(
                attack_number,
                progress_callback=progress_callback,
            )

            if not isinstance(attack_result, BuilderBaseAttackResult):
                return result(
                    status="failed",
                    reason="Attack workflow returned an invalid result.",
                    safety_stopped=True,
                )

            if attack_result.indeterminate:
                if (
                    attack_result.battle_entered
                    or current_battle_entered
                    or attack_result.stage == "battle_entry"
                ):
                    attacks_used = max(attacks_used, attack_number)
                return result(
                    status="indeterminate",
                    reason=(
                        attack_result.reason
                        or "Builder Base attack outcome is indeterminate."
                    ),
                    safety_stopped=True,
                    indeterminate=True,
                )

            if attack_result.battle_entered:
                current_battle_entered = True

            if current_battle_entered and not attack_result.result_verified:
                attacks_used = max(attacks_used, attack_number)
                return result(
                    status="indeterminate",
                    reason=(
                        attack_result.reason
                        or "Battle was entered but its result was not verified. "
                        "The attack will not be replayed."
                    ),
                    safety_stopped=True,
                    indeterminate=True,
                )

            if (
                attack_result.battle_entered is not True
                or attack_result.result_verified is not True
            ):
                return result(
                    status="failed",
                    reason=(
                        attack_result.reason
                        or "Attack did not reach a verified result."
                    ),
                    safety_stopped=True,
                )

            if attack_result.phase not in {"PHASE1", "PHASE2"}:
                return result(
                    status="indeterminate",
                    reason=(
                        "Attack result was reported without a valid "
                        "verified Builder Base phase."
                    ),
                    safety_stopped=True,
                    indeterminate=True,
                )

            attacks_completed += 1
            attacks_used = max(attacks_used, attack_number)
            progress_callback("attack_result_verified")
            current_battle_entered = False

            log.info(
                "[BB] Verified attack progress: %d/%d.",
                attacks_completed,
                attack_target,
            )

            gate_exit = apply_resource_gate("after_attack")
            if gate_exit is not None:
                return gate_exit

        check_cancelled()

        progress_callback("return_home")

        returned_home = return_home_step() is True
        if not returned_home:
            return result(
                status="failed",
                reason="Builder Base visit finished, but Home Village was not verified.",
                safety_stopped=True,
            )

        return result(
            status="completed",
            reason=(
                f"Builder Base visit completed. Verified attacks={attacks_completed}, "
                f"attempts used={attacks_used}/{attack_target}. Home Village confirmed."
            ),
            safety_stopped=False,
        )

    except WorkflowCancelled:
        if current_battle_entered:
            return result(
                status="indeterminate",
                reason=(
                    "Cancellation occurred after entering battle. "
                    "The attack will not be replayed."
                ),
                safety_stopped=True,
                indeterminate=True,
            )

        return result(
            status="interrupted",
            reason="Builder Base visit was cancelled.",
            safety_stopped=True,
        )

    except Exception as exc:
        log.exception("[BB] Builder Base workflow failed.")

        if current_battle_entered:
            return result(
                status="indeterminate",
                reason=(
                    f"{type(exc).__name__}: {exc}. "
                    "Battle had been entered; no replay is permitted."
                ),
                safety_stopped=True,
                indeterminate=True,
            )

        return result(
            status="failed",
            reason=f"{type(exc).__name__}: {exc}",
            safety_stopped=True,
        )
