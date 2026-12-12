"""Conservative recovery classification for persisted BoBot state."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from core.state.state_models import (
    validate_account_state,
    validate_application_state,
)


class RecoveryKind(StrEnum):
    CLEAN = "clean"
    INTERRUPTED_SESSION = "interrupted_session"
    INTERRUPTED_OPERATION = "interrupted_operation"
    INDETERMINATE_OPERATION = "indeterminate_operation"
    FAILED_OPERATION = "failed_operation"


@dataclass(frozen=True)
class RecoveryDecision:
    """Immutable description of the recovery action required."""

    kind: RecoveryKind
    requires_fresh_startup: bool
    resume_allowed: bool
    operation_indeterminate: bool
    reason: str
    previous_lifecycle: str
    previous_operation_status: str
    dispatched_actions: int
    last_known_stage: str | None


_UNCLEAN_LIFECYCLE_STATES = {
    "STARTING",
    "READY",
    "RUNNING",
    "STOP_REQUESTED",
    "STOPPING",
    "FAILED",
}


def classify_recovery(
    application_state: dict[str, Any],
    account_state: dict[str, Any],
) -> RecoveryDecision:
    """Classify persisted state without resuming or modifying any operation."""

    app = validate_application_state(application_state)
    account = validate_account_state(account_state)

    lifecycle = app["last_session"]["lifecycle_state"]
    operation = account["last_operation"]

    status = operation["status"]
    indeterminate = operation["indeterminate"]
    dispatched_actions = operation["dispatched_actions"]
    last_known_stage = operation["last_known_stage"]

    common = {
        "requires_fresh_startup": True,
        "resume_allowed": False,
        "previous_lifecycle": lifecycle,
        "previous_operation_status": status,
        "dispatched_actions": dispatched_actions,
        "last_known_stage": last_known_stage,
    }

    # A running operation may have dispatched actions even if the
    # persisted action count is zero or its last checkpoint is incomplete.
    if (
        indeterminate
        or status in {"running", "indeterminate"}
    ):
        return RecoveryDecision(
            kind=RecoveryKind.INDETERMINATE_OPERATION,
            operation_indeterminate=True,
            reason=(
                "The previous operation may have dispatched actions. "
                "Automatic resumption is prohibited."
            ),
            **common,
        )

    if status == "interrupted":
        return RecoveryDecision(
            kind=RecoveryKind.INTERRUPTED_OPERATION,
            operation_indeterminate=False,
            reason=(
                "The previous operation was interrupted. "
                "A fresh startup is required before new work."
            ),
            **common,
        )

    if status == "failed":
        return RecoveryDecision(
            kind=RecoveryKind.FAILED_OPERATION,
            operation_indeterminate=False,
            reason=(
                "The previous operation failed. "
                "A fresh startup is required; automatic resumption is prohibited."
            ),
            **common,
        )

    # A recovered operation is terminal. The lifecycle check still
    # requires fresh startup if the previous session was unclean.
    if lifecycle in _UNCLEAN_LIFECYCLE_STATES:
        return RecoveryDecision(
            kind=RecoveryKind.INTERRUPTED_SESSION,
            operation_indeterminate=False,
            reason=(
                "The previous application session did not end cleanly. "
                "A fresh startup is required."
            ),
            **common,
        )

    return RecoveryDecision(
        kind=RecoveryKind.CLEAN,
        operation_indeterminate=False,
        reason="The previous session ended cleanly.",
        **common,
    )
