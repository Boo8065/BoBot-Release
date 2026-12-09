"""Durable per-operation checkpoint updates for application session state."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable


def build_operation_progress_callback(
    *,
    account_state: dict,
    save_account_state: Callable[[dict], object],
    logger: object = None,
) -> Callable[..., None]:
    """Create the transactional callback used by attack and recovery steps.

    The callback validates progress events, updates the account's last
    operation, and rolls back its in-memory mutation if persistence fails.
    """
    log = logger if logger is not None else logging

    def persist_operation_progress(
        event, dispatched_actions=None, *, indeterminate=None
    ):
        """Persist one deployment, battle, reward, or lifecycle checkpoint."""
        deployment_events = {
            "deployment_started",
            "dispatching",
            "dispatched",
            "completed",
            "deployment_cancelled",
        }
        lifecycle_events = {
            "battle_monitor_started",
            "shutdown_deferred",
            "battle_verified",
            "cycle_attack_abandoned",
            "post_battle_rewards_completed",
            "operation_completed",
            "shutdown_completed",
            "recovery_completed",
        }
        allowed_events = deployment_events | lifecycle_events

        if not isinstance(event, str) or event not in allowed_events:
            raise ValueError(f"Unknown operation checkpoint event: {event!r}")

        operation = account_state["last_operation"]
        cycle_progress = account_state.get("cycle_progress")

        if event in deployment_events and dispatched_actions is None:
            raise ValueError(
                "Deployment checkpoints require dispatched_actions"
            )

        if dispatched_actions is None:
            dispatched_actions = operation["dispatched_actions"]

        if (
            not isinstance(dispatched_actions, int)
            or isinstance(dispatched_actions, bool)
            or dispatched_actions < 0
        ):
            raise ValueError(
                "dispatched_actions must be a nonnegative integer"
            )

        if indeterminate is not None and type(indeterminate) is not bool:
            raise ValueError("indeterminate must be a boolean or None")

        if event == "deployment_cancelled" and type(indeterminate) is not bool:
            raise ValueError(
                "deployment cancellation requires an indeterminate flag"
            )

        # Lifecycle events must not create or overwrite operations.
        # Recovery completion may close an operation that required recovery.
        if event in lifecycle_events:
            if event == "recovery_completed":
                if (
                    operation["status"]
                    not in {"running", "indeterminate", "interrupted", "failed"}
                    and not operation["indeterminate"]
                ):
                    return
            elif (
                operation["status"] != "running"
                and event != "cycle_attack_abandoned"
            ):
                return

        previous_operation = dict(operation)
        previous_cycle_progress = (
            dict(cycle_progress) if isinstance(cycle_progress, dict) else None
        )
        previous_updated_at = account_state.get("updated_at")
        checkpoint_time = datetime.now().isoformat(timespec="seconds")

        if event == "deployment_started":
            operation.update(
                {
                    "status": "running",
                    "operation_type": "attack",
                    "attack_profile": account_state["settings"][
                        "attack_profile"
                    ],
                    "selected_strategy": None,
                    "last_known_stage": event,
                    "dispatched_actions": dispatched_actions,
                    "indeterminate": False,
                    "started_at": checkpoint_time,
                    "ended_at": None,
                }
            )
        elif event == "deployment_cancelled":
            operation["last_known_stage"] = event
            operation["dispatched_actions"] = dispatched_actions
            operation["status"] = (
                "indeterminate" if indeterminate else "interrupted"
            )
            operation["indeterminate"] = indeterminate
            operation["ended_at"] = checkpoint_time
        elif event == "operation_completed":
            operation["last_known_stage"] = event
            operation["dispatched_actions"] = dispatched_actions
            operation["status"] = "completed"
            operation["indeterminate"] = False
            operation["ended_at"] = checkpoint_time
        elif event == "shutdown_completed":
            operation["last_known_stage"] = event
            operation["dispatched_actions"] = dispatched_actions
            operation["status"] = "interrupted"
            operation["indeterminate"] = False
            operation["ended_at"] = checkpoint_time
        elif event == "recovery_completed":
            # Preserve the original operation stage and action count.
            # Successful recovery closes the old operation without resuming it.
            operation["status"] = "recovered"
            operation["indeterminate"] = False
            operation["ended_at"] = checkpoint_time
        else:
            # Deployment "completed" means deployment only.
            # Battle and reward events also leave the operation running.
            operation["last_known_stage"] = (
                "deployment_completed" if event == "completed" else event
            )
            operation["dispatched_actions"] = dispatched_actions
            operation["status"] = "running"
            operation["indeterminate"] = False
            operation["ended_at"] = None

        if isinstance(cycle_progress, dict):
            if (
                event == "deployment_started"
                and cycle_progress.get("stage") == "home_village"
                and not cycle_progress.get("home_attack_in_progress", False)
            ):
                target = cycle_progress.get("home_attack_target", 3)
                cycle_progress["home_attacks_used"] = min(
                    target,
                    cycle_progress.get("home_attacks_used", 0) + 1,
                )
                cycle_progress["home_attack_in_progress"] = True
            elif event in {
                "battle_verified",
                "post_battle_rewards_completed",
                "cycle_attack_abandoned",
            }:
                cycle_progress["home_attack_in_progress"] = False

            if event == "operation_completed":
                cycle_progress["status"] = "completed"
                cycle_progress["stage"] = "complete"
                cycle_progress["home_attack_in_progress"] = False
            elif event == "shutdown_completed" and cycle_progress.get("status") == "running":
                cycle_progress["status"] = "interrupted"

        account_state["updated_at"] = checkpoint_time

        try:
            save_account_state(account_state)
        except Exception:
            operation.clear()
            operation.update(previous_operation)
            if previous_cycle_progress is not None:
                cycle_progress.clear()
                cycle_progress.update(previous_cycle_progress)
            account_state["updated_at"] = previous_updated_at
            raise

        log.info(
            "[PERSISTENCE] Operation checkpoint saved. "
            "event=%s dispatched_actions=%d",
            event,
            dispatched_actions,
        )

    return persist_operation_progress
