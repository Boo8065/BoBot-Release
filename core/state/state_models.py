"""Versioned application and account state models for BoBot.

This module defines data structures and validation only.
It performs no file I/O, device interaction, or gameplay operations.
"""

from __future__ import annotations

import copy
import re
from datetime import datetime
from typing import Any

from attack.hv_attack.attack_config import ATTACK_PROFILES
from attack.hv_attack.strategy_selection import EDRAG_STRATEGIES


CURRENT_STATE_SCHEMA_VERSION = 1
DEFAULT_MAX_SCOUT_VILLAGES = 30
MIN_CYCLE_ATTACKS = 1
MAX_CYCLE_ATTACKS = 5
DEFAULT_CYCLE_ATTACKS = 3
DEFAULT_ATTACK_RANGES = {
    "home_village": {"min_attacks": DEFAULT_CYCLE_ATTACKS, "max_attacks": DEFAULT_CYCLE_ATTACKS},
    "builder_base": {"min_attacks": DEFAULT_CYCLE_ATTACKS, "max_attacks": DEFAULT_CYCLE_ATTACKS},
}

_ACCOUNT_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+")

_LIFECYCLE_STATES = {
    "STARTING",
    "READY",
    "RUNNING",
    "STOP_REQUESTED",
    "STOPPING",
    "STOPPED",
    "FAILED",
}

_OPERATION_STATUSES = {
    "idle",
    "running",
    "interrupted",
    "indeterminate",
    "completed",
    "recovered",
    "failed",
}

_BUILDER_BASE_STATUSES = {
    "idle",
    "running",
    "interrupted",
    "indeterminate",
    "completed",
    "failed",
}

_DEFAULT_BUILDER_BASE_STATE = {
    "attack_target": 3,
    "attacks_completed": 0,
    "attacks_used": 0,
    "current_attack": 0,
    "status": "idle",
    "last_known_stage": None,
    "indeterminate": False,
    "started_at": None,
    "ended_at": None,
}

_DEFAULT_CYCLE_PROGRESS = {
    "status": "idle",
    "stage": "idle",
    "home_attacks_used": 0,
    "home_attack_target": 3,
    "home_attack_in_progress": False,
}

_DEFAULT_LOOT_THRESHOLDS = {
    "gold": 650000,
    "elixir": 650000,
    "dark_elixir": 5000,
}

_DEFAULT_MODULE_SETTINGS = {
    # Preserve the currently shipped account workflow unless an operator
    # explicitly disables a module in that account's profile.
    "builder_base_visit": True,
    "builder_base_attacks": True,
    "home_base_spam_attacks": False,
    "builder_base_spam_attacks": False,
    "ranked_attacks": True,
    "troop_donation": True,
    "troop_requests": True,
    "clan_capital_collection": True,
    "force_star_bonus_when_full": True,
}

# Limited-time events, saved per worker in that worker's application state.
_DEFAULT_EVENT_SETTINGS = {
    "pick_a_reward": False,
    "crafting_event": False,
}

_DEFAULT_CYCLE_REST_SETTINGS = {
    "min_minutes": 1,
    "max_minutes": 2,
}


def _validate_account_id(account_id: Any) -> None:
    if (
        not isinstance(account_id, str)
        or _ACCOUNT_ID_PATTERN.fullmatch(account_id) is None
    ):
        raise ValueError("invalid account ID")


def _validate_schema_version(state: dict[str, Any]) -> None:
    version = state.get("schema_version")

    if type(version) is not int or version != CURRENT_STATE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported state schema version: {version!r}"
        )


def _validate_optional_timestamp(value: Any, field: str) -> None:
    if value is None:
        return

    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string or None")

    if len(value) <= 10 or value[10] not in ("T", "t"):
        raise ValueError(f"{field} must be a valid ISO 8601 timestamp")

    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"{field} must be a valid ISO 8601 timestamp"
        ) from exc


def _validate_builder_base_state(value: Any) -> dict[str, Any]:
    """Validate independent Builder Base progress state."""
    if not isinstance(value, dict):
        raise ValueError("builder_base must be a dictionary")

    # Existing profiles predate the separate used-attempt counter. Preserve
    # their verified count as the best available starting point.
    value = copy.deepcopy(value)
    if "attacks_used" not in value:
        verified = value.get("attacks_completed", 0)
        status = value.get("status")
        stage = value.get("last_known_stage")
        current = value.get("current_attack", 0)
        uncertain_attempt_stages = {
            "battle_entered",
            "phase_verification",
            "phase1_verified",
            "phase1_troop_deployment_completed",
            "phase2_verified",
            "phase2_troop_deployment_completed",
            "battle_result_verified",
            "result_monitor",
            "return_to_builder_home",
        }
        value["attacks_used"] = max(
            verified,
            current
            if status == "indeterminate" or stage in uncertain_attempt_stages
            else verified,
        )
    required_fields = set(_DEFAULT_BUILDER_BASE_STATE)
    if set(value) != required_fields:
        raise ValueError(
            "builder_base must contain exactly the required fields"
        )

    target = value["attack_target"]
    completed = value["attacks_completed"]
    current = value["current_attack"]
    used = value["attacks_used"]

    if type(target) is not int or target <= 0:
        raise ValueError("builder_base attack_target must be positive")

    if type(completed) is not int or not 0 <= completed <= target:
        raise ValueError(
            "builder_base attacks_completed must be between zero and attack_target"
        )

    if type(current) is not int or not 0 <= current <= target:
        raise ValueError(
            "builder_base current_attack must be between zero and attack_target"
        )

    if type(used) is not int or not completed <= used <= target:
        raise ValueError(
            "builder_base attacks_used must be between attacks_completed and attack_target"
        )

    status = value["status"]
    if (
        not isinstance(status, str)
        or status not in _BUILDER_BASE_STATUSES
    ):
        raise ValueError("invalid Builder Base status")

    stage = value["last_known_stage"]
    if stage is not None and not isinstance(stage, str):
        raise ValueError(
            "builder_base last_known_stage must be a string or None"
        )

    indeterminate = value["indeterminate"]
    if type(indeterminate) is not bool:
        raise ValueError(
            "builder_base indeterminate must be a boolean"
        )

    if status == "indeterminate" and not indeterminate:
        raise ValueError(
            "indeterminate Builder Base state must be marked indeterminate"
        )

    if indeterminate and status != "indeterminate":
        raise ValueError(
            "indeterminate Builder Base state must use indeterminate status"
        )

    _validate_optional_timestamp(
        value["started_at"], "builder_base started_at"
    )
    _validate_optional_timestamp(
        value["ended_at"], "builder_base ended_at"
    )

    return copy.deepcopy(value)


def worker_event_settings(application_state: Any) -> dict[str, bool]:
    """Return one worker's event switches. Anything not saved is off."""
    shared = (
        application_state.get("shared_settings", {})
        if isinstance(application_state, dict)
        else {}
    )
    events = shared.get("events", {})
    if not isinstance(events, dict):
        raise ValueError("shared_settings.events must be a dictionary")
    if set(events) - set(_DEFAULT_EVENT_SETTINGS):
        raise ValueError("shared_settings.events contains an unknown event")
    if any(type(enabled) is not bool for enabled in events.values()):
        raise ValueError("each shared_settings.events value must be a boolean")
    return {**_DEFAULT_EVENT_SETTINGS, **events}


def new_application_state(
    last_active_account: str = "account_1",
) -> dict[str, Any]:
    """Return a new application state with safe defaults."""
    _validate_account_id(last_active_account)

    return {
        "schema_version": CURRENT_STATE_SCHEMA_VERSION,
        "last_active_account": last_active_account,
        "last_session": {
            "lifecycle_state": "STOPPED",
            "shutdown_reason": None,
            "started_at": None,
            "ended_at": None,
        },
        "shared_settings": {},
        "updated_at": None,
    }


def validate_application_state(
    state: dict[str, Any],
) -> dict[str, Any]:
    """Validate application state and return an independent copy."""
    if not isinstance(state, dict):
        raise ValueError("application state must be a dictionary")

    _validate_schema_version(state)

    _validate_account_id(state.get("last_active_account"))

    session = state.get("last_session")
    if not isinstance(session, dict):
        raise ValueError("last_session must be a dictionary")

    lifecycle_state = session.get("lifecycle_state")
    if (
        not isinstance(lifecycle_state, str)
        or lifecycle_state not in _LIFECYCLE_STATES
    ):
        raise ValueError("invalid lifecycle state")

    shutdown_reason = session.get("shutdown_reason")
    if shutdown_reason is not None and not isinstance(shutdown_reason, str):
        raise ValueError("shutdown_reason must be a string or None")

    _validate_optional_timestamp(session.get("started_at"), "started_at")
    _validate_optional_timestamp(session.get("ended_at"), "ended_at")
    _validate_optional_timestamp(state.get("updated_at"), "updated_at")

    shared_settings = state.get("shared_settings")
    if not isinstance(shared_settings, dict):
        raise ValueError("shared_settings must be a dictionary")
    worker_event_settings(state)

    return copy.deepcopy(state)


def new_account_state(account_id: str) -> dict[str, Any]:
    """Return a new account state with validated default settings."""
    _validate_account_id(account_id)

    return {
        "schema_version": CURRENT_STATE_SCHEMA_VERSION,
        "account_id": account_id,
        "settings": {
            "attack_profile": "e_drag",
            "loot_thresholds": copy.deepcopy(_DEFAULT_LOOT_THRESHOLDS),
            "max_scout_villages": DEFAULT_MAX_SCOUT_VILLAGES,
            "modules": copy.deepcopy(_DEFAULT_MODULE_SETTINGS),
            "cycle_rest": copy.deepcopy(_DEFAULT_CYCLE_REST_SETTINGS),
            "attack_ranges": copy.deepcopy(DEFAULT_ATTACK_RANGES),
        },
        "last_operation": {
            "status": "idle",
            "operation_type": None,
            "attack_profile": None,
            "selected_strategy": None,
            "last_known_stage": None,
            "dispatched_actions": 0,
            "indeterminate": False,
            "started_at": None,
            "ended_at": None,
        },
        "builder_base": copy.deepcopy(_DEFAULT_BUILDER_BASE_STATE),
        "cycle_progress": copy.deepcopy(_DEFAULT_CYCLE_PROGRESS),
        "updated_at": None,
    }


def validate_account_state(
    state: dict[str, Any],
    *,
    expected_account_id: str | None = None,
) -> dict[str, Any]:
    """Validate account state and return an independent copy."""
    if not isinstance(state, dict):
        raise ValueError("account state must be a dictionary")

    _validate_schema_version(state)

    account_id = state.get("account_id")
    _validate_account_id(account_id)

    if expected_account_id is not None:
        _validate_account_id(expected_account_id)
        if account_id != expected_account_id:
            raise ValueError("account ID does not match expected account")

    village_name = state.get("village_name")
    if village_name is not None and (
        not isinstance(village_name, str) or not village_name.strip()
    ):
        raise ValueError("village_name must be a non-empty string")

    settings = state.get("settings")
    if not isinstance(settings, dict):
        raise ValueError("settings must be a dictionary")

    profile = settings.get("attack_profile")
    if not isinstance(profile, str) or profile not in ATTACK_PROFILES:
        raise ValueError("unknown attack profile")
    for flag in ("use_saved_attack_profile", "use_saved_loot_thresholds"):
        if type(settings.get(flag, False)) is not bool:
            raise ValueError(f"settings.{flag} must be a boolean")

    thresholds = settings.get("loot_thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("loot_thresholds must be a dictionary")

    required_resources = {"gold", "elixir", "dark_elixir"}
    if set(thresholds) != required_resources:
        raise ValueError("loot_thresholds must contain exactly gold, elixir, and dark_elixir")

    for resource, value in thresholds.items():
        if type(value) is not int or value < 0:
            raise ValueError(
                f"{resource} threshold must be a non-negative integer"
            )

    max_villages = settings.get("max_scout_villages")
    if type(max_villages) is not int or max_villages <= 0:
        raise ValueError("max_scout_villages must be a positive integer")

    modules = settings.get("modules", {})
    if not isinstance(modules, dict):
        raise ValueError("settings.modules must be a dictionary")
    if set(modules) - set(_DEFAULT_MODULE_SETTINGS):
        raise ValueError("settings.modules contains an unknown module")
    normalized_modules = copy.deepcopy(_DEFAULT_MODULE_SETTINGS)
    normalized_modules.update(modules)
    if any(type(enabled) is not bool for enabled in normalized_modules.values()):
        raise ValueError("each settings.modules value must be a boolean")

    cycle_rest = settings.get("cycle_rest", {})
    if not isinstance(cycle_rest, dict):
        raise ValueError("settings.cycle_rest must be a dictionary")
    if set(cycle_rest) - set(_DEFAULT_CYCLE_REST_SETTINGS):
        raise ValueError("settings.cycle_rest contains an unknown setting")
    normalized_cycle_rest = copy.deepcopy(_DEFAULT_CYCLE_REST_SETTINGS)
    normalized_cycle_rest.update(cycle_rest)
    minimum_rest = normalized_cycle_rest["min_minutes"]
    maximum_rest = normalized_cycle_rest["max_minutes"]
    if (
        type(minimum_rest) is not int
        or type(maximum_rest) is not int
        or not 1 <= minimum_rest <= maximum_rest <= 30
    ):
        raise ValueError(
            "cycle rest must satisfy 1 <= min_minutes <= max_minutes <= 30"
        )

    attack_ranges = settings.get("attack_ranges", {})
    if not isinstance(attack_ranges, dict) or attack_ranges.keys() - DEFAULT_ATTACK_RANGES.keys():
        raise ValueError("settings.attack_ranges must contain known bases")
    normalized_ranges = copy.deepcopy(DEFAULT_ATTACK_RANGES)
    for base, configured_range in attack_ranges.items():
        limits = normalized_ranges[base]
        if not isinstance(configured_range, dict) or configured_range.keys() - limits.keys():
            raise ValueError(f"Invalid attack range for {base}")
        limits.update(configured_range)
        minimum, maximum = limits["min_attacks"], limits["max_attacks"]
        if (
            type(minimum) is not int or type(maximum) is not int
            or not MIN_CYCLE_ATTACKS <= minimum <= maximum <= MAX_CYCLE_ATTACKS
        ):
            raise ValueError(f"{base} attack range must satisfy 1 <= min_attacks <= max_attacks <= 5")

    operation = state.get("last_operation")
    if not isinstance(operation, dict):
        raise ValueError("last_operation must be a dictionary")

    status = operation.get("status")
    if (
        not isinstance(status, str)
        or status not in _OPERATION_STATUSES
    ):
        raise ValueError("unknown operation status")

    operation_profile = operation.get("attack_profile")
    if operation_profile is not None:
        if (
            not isinstance(operation_profile, str)
            or operation_profile not in ATTACK_PROFILES
        ):
            raise ValueError("invalid operation attack profile")

    strategy = operation.get("selected_strategy")
    if strategy is not None:
        if operation_profile != "e_drag" or strategy not in EDRAG_STRATEGIES:
            raise ValueError("invalid strategy for operation attack profile")

    dispatched_actions = operation.get("dispatched_actions")
    if type(dispatched_actions) is not int or dispatched_actions < 0:
        raise ValueError("dispatched_actions must be a non-negative integer")

    indeterminate = operation.get("indeterminate")
    if type(indeterminate) is not bool:
        raise ValueError("indeterminate must be a boolean")

    if status == "indeterminate" and not indeterminate:
        raise ValueError("indeterminate operation must be marked indeterminate")

    for field in ("operation_type", "last_known_stage"):
        value = operation.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{field} must be a string or None")

    _validate_optional_timestamp(operation.get("started_at"), "started_at")
    _validate_optional_timestamp(operation.get("ended_at"), "ended_at")

    # Older account profiles do not contain the module settings or Builder Base state.
    state = copy.deepcopy(state)
    state["settings"]["modules"] = normalized_modules
    state["settings"]["cycle_rest"] = normalized_cycle_rest
    state["settings"]["attack_ranges"] = normalized_ranges

    # Older account profiles do not contain Builder Base state.
    # Supply defaults only when the field is absent; never repair
    # malformed state that was explicitly persisted.
    if "builder_base" not in state:
        state["builder_base"] = copy.deepcopy(
            _DEFAULT_BUILDER_BASE_STATE
        )
    else:
        builder_state = state["builder_base"]
        if not isinstance(builder_state, dict):
            raise ValueError("builder_base must be a dictionary")

    # Migrate progress fields for existing profiles without changing their
    # saved cycle behavior. Runtime recovery will reconcile an open attempt.
    if "cycle_progress" not in state:
        migrated_cycle = copy.deepcopy(_DEFAULT_CYCLE_PROGRESS)
        builder_state = state.get("builder_base", {})
        if isinstance(builder_state, dict) and builder_state.get("status") in {
            "running", "interrupted", "indeterminate"
        }:
            migrated_cycle.update(
                {
                    "status": "interrupted",
                    "stage": "builder_base",
                    # Builder Base is only entered after the Home Village
                    # phase succeeds, so older profiles can resume at BB.
                    "home_attacks_used": 3,
                }
            )
        else:
            last_operation = state.get("last_operation", {})
            if (
                isinstance(last_operation, dict)
                and last_operation.get("operation_type") == "attack"
                and last_operation.get("status")
                in {"running", "interrupted", "indeterminate"}
            ):
                migrated_cycle.update(
                    {
                        "status": "interrupted",
                        "stage": "home_village",
                        # Older profiles did not save cycle attack counts.
                        # Reserve the one in-flight attack so it is not replayed.
                        "home_attacks_used": 1,
                        "home_attack_in_progress": True,
                    }
                )
        state["cycle_progress"] = migrated_cycle
    else:
        cycle = state["cycle_progress"]
        if not isinstance(cycle, dict):
            raise ValueError("cycle_progress must be a dictionary")
        merged_cycle = copy.deepcopy(_DEFAULT_CYCLE_PROGRESS)
        merged_cycle.update(cycle)
        state["cycle_progress"] = merged_cycle

    cycle = state["cycle_progress"]
    if cycle["status"] not in {"idle", "running", "interrupted", "completed"}:
        raise ValueError("invalid cycle_progress status")
    if cycle["stage"] not in {"idle", "home_village", "builder_base", "complete"}:
        raise ValueError("invalid cycle_progress stage")
    for field in ("home_attacks_used", "home_attack_target"):
        value = cycle[field]
        if type(value) is not int or value < 0:
            raise ValueError(f"cycle_progress {field} must be a non-negative integer")
    if cycle["home_attack_target"] <= 0 or cycle["home_attacks_used"] > cycle["home_attack_target"]:
        raise ValueError("invalid Home Village cycle attack progress")
    if type(cycle["home_attack_in_progress"]) is not bool:
        raise ValueError("cycle_progress home_attack_in_progress must be a boolean")

    state["builder_base"] = _validate_builder_base_state(
        state["builder_base"]
    )

    _validate_optional_timestamp(state.get("updated_at"), "updated_at")

    return copy.deepcopy(state)
