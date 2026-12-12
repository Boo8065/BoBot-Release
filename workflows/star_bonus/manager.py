
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.runtime.lifecycle import DonationScreenRecoveryRequired, ScoutingLimitReached, WorkflowCancelled
from core.screen_state.coordinator import ScreenStateResult
from vision.home_village.star_bonus_detection import (
    detect_star_bonus_screen,
)
from workflows.star_bonus.chest_handler import (
    handle_star_bonus_chest,
)
from workflows.star_bonus.claim_handler import (
    claim_star_bonus_reward,
)

HOME_VILLAGE_VERIFIED = "HOME_VILLAGE_CANDIDATE"
PROGRESS_NOT_FULL = "NOT_FULL"
PROGRESS_FULL = "FULL"


class _PostReturnOverlayFound(Exception):
    def __init__(self, resolution):
        self.resolution = resolution

CHEST_STATES = {"FIRST_CHEST", "SECOND_CHEST"}
REWARD_STATE = "REWARD_SCREEN"
STAR_BONUS_POLL_MAX_ATTEMPTS = 20
STAR_BONUS_POLL_INTERVAL_SECONDS = 1.0


@dataclass(frozen=True)
class StarBonusManagerResult:
    success: bool
    completed: bool
    verification_state: str
    attacks_completed: int
    chests_opened: int
    reason: str


def _result(
    *,
    success: bool,
    completed: bool,
    attacks_completed: int,
    chests_opened: int,
    reason: str,
    verification_state: str = "UNKNOWN",
) -> StarBonusManagerResult:
    return StarBonusManagerResult(
        success=success,
        completed=completed,
        verification_state=verification_state,
        attacks_completed=attacks_completed,
        chests_opened=chests_opened,
        reason=reason,
    )


def _verify_home_village(verify_home_village: Callable[[], Any]):
    result = verify_home_village()

    state = getattr(result, "state", "UNKNOWN")
    reason = getattr(
        result,
        "reason",
        "No Home Village verification reason supplied.",
    )

    if state != HOME_VILLAGE_VERIFIED:
        raise RuntimeError(
            "Home Village verification failed during Star Bonus: "
            + str(reason)
        )

    return result


def _validate_star_bonus_attack(attack_result) -> str | None:
    if not isinstance(attack_result, dict):
        return "Attack workflow returned an invalid result."

    scout_result = attack_result.get("scout_result")
    if scout_result is None:
        return "Attack workflow returned no scouting result."

    if not getattr(scout_result, "success", False):
        return "Star Bonus scouting did not complete successfully."

    if not getattr(scout_result, "target_found", False):
        return "No qualifying target was found for the Star Bonus attack."

    live_result = attack_result.get("live_result")
    if live_result is None:
        return "Star Bonus attack did not execute live deployment."

    if not getattr(live_result, "accepted", False):
        return "Star Bonus live deployment was not accepted."

    if not getattr(live_result, "completed", False):
        return "Star Bonus live deployment did not complete."

    if getattr(live_result, "stopped", True):
        return "Star Bonus deployment reported a stopped execution."

    if getattr(live_result, "indeterminate", True):
        return "Star Bonus deployment outcome is indeterminate."

    return None


def _validate_screenshot(source, description: str):
    if isinstance(source, np.ndarray):
        if (
            source.size == 0
            or source.dtype != np.uint8
            or source.ndim not in (2, 3)
            or (
                source.ndim == 3
                and source.shape[2] not in (3, 4)
            )
        ):
            raise ValueError(f"{description} frame is invalid.")
        return source

    if source is None:
        raise ValueError(f"{description} is missing.")

    screenshot_path = Path(source)
    if (
        not screenshot_path.is_file()
        or screenshot_path.stat().st_size == 0
    ):
        raise ValueError(f"{description} is missing or empty.")

    return screenshot_path


def _validate_battle_result(battle_result) -> str | None:
    if battle_result is None:
        return "Star Bonus battle workflow returned no result."

    if not getattr(battle_result, "success", False):
        return "Star Bonus battle monitoring was unsuccessful."

    state = getattr(battle_result, "verification_state", "UNKNOWN")

    if state not in (
        "FIRST_CHEST",
        "SECOND_CHEST",
        "REWARD_SCREEN",
        "FULL",
        "NOT_FULL",
    ):
        return (
            "Star Bonus post-battle screen was not positively identified "
            f"(state={state!r})."
        )

    screenshot = getattr(battle_result, "post_return_frame", None)
    if screenshot is None:
        screenshot = getattr(
            battle_result, "post_return_screenshot", None
        )

    try:
        _validate_screenshot(screenshot, "Star Bonus post-return screenshot")
    except (TypeError, ValueError, OSError) as exc:
        return str(exc)

    return None


def run_star_bonus_manager(
    *,
    project_dir: str | Path,
    attack_step: Callable[[], object],
    battle_step: Callable[[object, Callable], object],
    capture_screenshot: Callable[[str], str | Path] | None = None,
    capture_screenshot_frame: Callable[..., np.ndarray] | None = None,
    verify_home_village: Callable[[], Any],
    tap: Callable[[int, int], Any],
    sleep: Callable[[float], None],
    logger=None,
    threshold: float = 0.80,
    cancel_check: Callable[[], bool] | None = None,
    observe_screen: Callable[..., object] | None = None,
    max_attacks: int | None = None,
    verify_post_return_home: Callable[..., Any] | None = None,
) -> StarBonusManagerResult:
    """Run Star Bonus priority attacks within an optional attack allowance.

    This manager owns the Star Bonus attack loop, chest handling, reward
    claim, and final Home Village verification. When ``max_attacks`` is
    reached before the bonus completes, it yields safely at verified Home
    Village so the enclosing bounded farming cycle can continue or finish.

    It deliberately does not read resource HUD data or collect resources.
    """

    log = logger or logging.getLogger(__name__)

    if max_attacks is not None and (
        not isinstance(max_attacks, int)
        or isinstance(max_attacks, bool)
        or max_attacks <= 0
    ):
        raise ValueError("max_attacks must be a positive integer or None")

    def check_cancelled() -> None:
        if cancel_check is not None and cancel_check() is True:
            raise WorkflowCancelled(
                "Star Bonus cancelled at a safe Home Village boundary."
            )

    project_dir = Path(project_dir)

    attacks_completed = 0
    chests_opened = 0

    if capture_screenshot is None and capture_screenshot_frame is None:
        raise ValueError("A screenshot capture callback is required.")

    if capture_screenshot is not None and not callable(capture_screenshot):
        raise TypeError("capture_screenshot must be callable or None.")

    if (
        capture_screenshot_frame is not None
        and not callable(capture_screenshot_frame)
    ):
        raise TypeError(
            "capture_screenshot_frame must be callable or None."
        )

    capture_frame_kwargs = (
        {"capture_screenshot_frame": capture_screenshot_frame}
        if capture_screenshot_frame is not None
        else {}
    )

    def capture_current_screenshot(label: str):
        if capture_screenshot_frame is not None:
            source = capture_screenshot_frame(label)
        else:
            source = capture_screenshot(label)

        return _validate_screenshot(
            source, f"Screenshot capture '{label}'"
        )

    def report_screen(screen, *, operation: str) -> None:
        if observe_screen is None:
            return

        state = str(getattr(screen, "state", "UNKNOWN"))
        recognized_states = (
            CHEST_STATES
            | {
                REWARD_STATE,
                PROGRESS_FULL,
                PROGRESS_NOT_FULL,
            }
        )
        recognized = state in recognized_states

        observe_screen(
            "recognized" if recognized else "unknown",
            workflow="star_bonus",
            operation=operation,
            observed_screen=state if recognized else None,
            reason=str(getattr(screen, "reason", "Unrecognized screen")),
        )

    def stop(reason: str) -> StarBonusManagerResult:
        log.error("[STAR BONUS] SAFETY STOP: %s", reason)
        return _result(
            success=False,
            completed=False,
            attacks_completed=attacks_completed,
            chests_opened=chests_opened,
            reason=reason,
        )

    def claim_reward(screenshot_path: str | Path | np.ndarray):
        nonlocal chests_opened

        claim_result = claim_star_bonus_reward(
            project_dir=project_dir,
            screenshot_path=screenshot_path,
            tap=tap,
            capture_screenshot=capture_screenshot,
            **capture_frame_kwargs,
            verify_home_village=verify_home_village,
            sleep=sleep,
            log=log.info,
            threshold=threshold,
        )

        if not claim_result.success:
            raise RuntimeError(claim_result.reason)

        claim_screenshot = getattr(
            claim_result, "screenshot_frame", None
        )
        if claim_screenshot is None:
            claim_screenshot = getattr(
                claim_result, "screenshot_path", None
            )

        if claim_result.resulting_state == "SECOND_CHEST":
            if claim_screenshot is None:
                raise RuntimeError(
                    "Claim handler identified the second chest but "
                    "returned no screenshot."
                )

            log.info(
                "[STAR BONUS] Claim completed; handing the second chest "
                "to the chest-opening handler."
            )

            outcome = open_chest(
                "SECOND_CHEST",
                claim_screenshot,
                after_claim=True,
            )

            if outcome is None:
                raise RuntimeError(
                    "Post-claim second chest did not produce a final result."
                )

            return outcome

        if claim_result.resulting_state != HOME_VILLAGE_VERIFIED:
            raise RuntimeError(
                "Reward claim returned an unexpected state: "
                f"{claim_result.resulting_state!r}"
            )

        # Retain compatibility with existing claim-handler integrations.
        return _result(
            success=True,
            completed=True,
            attacks_completed=attacks_completed,
            chests_opened=chests_opened,
            verification_state=HOME_VILLAGE_VERIFIED,
            reason="Star Bonus reward claimed and Home Village verified.",
        )

    
    def open_chest(
        chest_state: str,
        screenshot_path: str | Path | np.ndarray,
        *,
        after_claim: bool = False,
    ):
        nonlocal chests_opened

        chest_result = handle_star_bonus_chest(
            project_dir=project_dir,
            screenshot_path=screenshot_path,
            tap=tap,
            capture_screenshot=capture_screenshot,
            **capture_frame_kwargs,
            verify_home_village=verify_home_village,
            sleep=sleep,
            log=log.info,
            threshold=threshold,
        )

        if not chest_result.success:
            raise RuntimeError(chest_result.reason)

        chests_opened += 1

        resulting_state = chest_result.resulting_state
        resulting_screenshot = getattr(
            chest_result, "screenshot_frame", None
        )
        if resulting_screenshot is None:
            resulting_screenshot = getattr(
                chest_result, "screenshot_path", None
            )

        if resulting_screenshot is None:
            raise RuntimeError(
                "Chest handler returned no resulting screenshot."
            )

        if chest_state == "SECOND_CHEST":
            if after_claim:
                if resulting_state != HOME_VILLAGE_VERIFIED:
                    raise RuntimeError(
                        "The second chest was opened after Claim, but "
                        "Home Village was not verified after Continue. "
                        f"Resulting state: {resulting_state!r}"
                    )

                log.info(
                    "[STAR BONUS] Post-claim second chest opened; "
                    "Continue completed and Home Village verified."
                )

                return _result(
                    success=True,
                    completed=True,
                    attacks_completed=attacks_completed,
                    chests_opened=chests_opened,
                    verification_state=HOME_VILLAGE_VERIFIED,
                    reason=(
                        "Claim tapped; second chest opened with four taps; "
                        "Continue completed; Home Village verified."
                    ),
                )

            if resulting_state != REWARD_STATE:
                raise RuntimeError(
                    "Second chest did not produce the expected reward screen."
                )

            return claim_reward(resulting_screenshot)

        if chest_state == "FIRST_CHEST":
            if resulting_state == "SECOND_CHEST":
                log.info(
                    "[STAR BONUS] First chest opened directly into "
                    "the second chest."
                )
                return open_chest(
                    "SECOND_CHEST",
                    resulting_screenshot,
                )

            if resulting_state == REWARD_STATE:
                log.info(
                    "[STAR BONUS] First chest opened directly into "
                    "the reward screen."
                )
                return claim_reward(resulting_screenshot)

            if resulting_state == HOME_VILLAGE_VERIFIED:
                log.info(
                    "[STAR BONUS] First chest opened; "
                    "Home Village verified."
                )
                return None

            raise RuntimeError(
                "First chest produced an unexpected resulting state: "
                f"{resulting_state!r}"
            )

        raise RuntimeError(
            f"Unsupported chest type: {chest_state!r}"
        )

        return None

    try:
        check_cancelled()
        log.info("[STAR BONUS] Starting priority phase.")

        # Startup is expected to have verified Home Village already,
        # but verify again before making Star Bonus decisions.
        _verify_home_village(verify_home_village)

        initial_screenshot = capture_current_screenshot(
            "star_bonus_initial"
        )

        initial = detect_star_bonus_screen(
            initial_screenshot,
            project_dir,
            home_village_verified=True,
            threshold=threshold,
        )

        report_screen(
            initial,
            operation="initial_assessment",
        )

        log.info(
            "[STAR BONUS] Initial state=%s score=%.3f reason=%s",
            initial.state,
            initial.score,
            initial.reason,
        )

        if initial.state == "FIRST_CHEST":
            outcome = open_chest("FIRST_CHEST", initial_screenshot)
            if outcome is not None:
                return outcome

        elif initial.state == "SECOND_CHEST":
            outcome = open_chest("SECOND_CHEST", initial_screenshot)
            if outcome is not None:
                return outcome

        elif initial.state == REWARD_STATE:
            return claim_reward(initial_screenshot)

        elif initial.state == PROGRESS_FULL:
            log.info(
                "[STAR BONUS] Five-star progress is already full. "
                "Skipping Star Bonus and continuing normal farming."
            )
            return _result(
                success=True,
                completed=True,
                attacks_completed=attacks_completed,
                chests_opened=chests_opened,
                reason="Star Bonus already completed; normal farming may proceed.",
                verification_state=HOME_VILLAGE_VERIFIED,
            )

        elif initial.state != PROGRESS_NOT_FULL:
            return stop(
                "Initial Star Bonus state is unknown: " + initial.reason
            )

        baseline_filled_count = getattr(initial, "filled_count", None)
        post_return_progress_increased = False

        # Re-evaluate progress after handling an initial first chest.
        if chests_opened:
            _verify_home_village(verify_home_village)

            progress_screenshot = capture_current_screenshot(
                "star_bonus_progress"
            )

            progress = detect_star_bonus_screen(
                progress_screenshot,
                project_dir,
                home_village_verified=True,
                threshold=threshold,
            )
            report_screen(
                progress,
                operation="initial_assessment",
            )

            baseline_filled_count = getattr(
                progress, "filled_count", baseline_filled_count
            )

            if progress.state == "SECOND_CHEST":
                outcome = open_chest("SECOND_CHEST", progress_screenshot)
                if outcome is not None:
                    return outcome

            if progress.state == REWARD_STATE:
                return claim_reward(progress_screenshot)

            if progress.state == PROGRESS_FULL:
                return stop(
                    "Star Bonus is full, but the second chest was not "
                    "positively identified."
                )

            if progress.state != PROGRESS_NOT_FULL:
                return stop(
                    "Star Bonus progress could not be verified after "
                    "opening the first chest."
                )

        while True:
            check_cancelled()
            log.info(
                "[STAR BONUS] Starting bonus attack %d.",
                attacks_completed + 1,
            )

            post_return_progress_increased = False
            attack_result = attack_step()
            attack_error = _validate_star_bonus_attack(attack_result)

            if attack_error:
                return stop(attack_error)

            # This resolver is called by the battle monitor only after
            # Return Home has been positively detected and tapped.
            def resolve_post_return_screen(screenshot_path):
                nonlocal post_return_progress_increased
                screenshot_path = _validate_screenshot(
                    screenshot_path, "Post-return screenshot"
                )

                # The first frame may still show the transition from battle.
                # Check it for chest/reward templates before verifying Home Village.
                screen = detect_star_bonus_screen(
                    screenshot_path,
                    project_dir,
                    home_village_verified=False,
                    threshold=threshold,
                )

                report_screen(
                    screen,
                    operation="post_return_poll",
                )

                if screen.state in CHEST_STATES or screen.state == REWARD_STATE:
                    return screen

                def inspect_verification_frame(frame):
                    overlay = detect_star_bonus_screen(
                        frame, project_dir, home_village_verified=False, threshold=threshold,
                    )
                    if overlay.state in CHEST_STATES or overlay.state == REWARD_STATE:
                        report_screen(overlay, operation="post_return_poll")
                        raise _PostReturnOverlayFound(ScreenStateResult(
                            state=overlay.state, reason=overlay.reason,
                            source="star_bonus_home_verification", frame=frame,
                        ))

                try:
                    if verify_post_return_home is None:
                        _verify_home_village(verify_home_village)
                    else:
                        _verify_home_village(lambda: verify_post_return_home(inspect_verification_frame))
                except _PostReturnOverlayFound as found:
                    return found.resolution

                last_screen = screen
                progress_increased = False

                # Home Village can appear before the game registers earned stars.
                # Use fresh RAM screenshots instead of reusing the transition frame.
                for poll_number in range(1, STAR_BONUS_POLL_MAX_ATTEMPTS + 1):
                    check_cancelled()

                    poll_screenshot = capture_current_screenshot(
                        f"star_bonus_post_return_poll_{poll_number}"
                    )

                    last_screen = detect_star_bonus_screen(
                        poll_screenshot,
                        project_dir,
                        home_village_verified=True,
                        threshold=threshold,
                    )

                    report_screen(
                        last_screen,
                        operation="post_return_poll",
                    )

                    log.info(
                        "[STAR BONUS] Post-return poll %d/%d: "
                        "state=%s filled_stars=%s baseline=%s",
                        poll_number,
                        STAR_BONUS_POLL_MAX_ATTEMPTS,
                        last_screen.state,
                        getattr(last_screen, "filled_count", None),
                        baseline_filled_count,
                    )

                    if last_screen.state in CHEST_STATES or last_screen.state == REWARD_STATE:
                        return ScreenStateResult(
                            state=last_screen.state,
                            reason=last_screen.reason,
                            source="star_bonus_post_return_poll",
                            frame=poll_screenshot,
                        )

                    if last_screen.state == PROGRESS_FULL:
                        return last_screen

                    if last_screen.state == PROGRESS_NOT_FULL:
                        current_count = getattr(
                            last_screen, "filled_count", None
                        )

                        # Compatibility with older detector mocks and callers.
                        if current_count is None or baseline_filled_count is None:
                            return last_screen

                        if current_count < baseline_filled_count:
                            raise RuntimeError(
                                "Star Bonus progress count decreased after battle; "
                                "refusing to start another attack."
                            )

                        if current_count > baseline_filled_count:
                            progress_increased = True

                    elif last_screen.state != "UNKNOWN":
                        raise RuntimeError(
                            "Unexpected Star Bonus state during post-return polling: "
                            f"{last_screen.state!r}."
                        )

                    if poll_number < STAR_BONUS_POLL_MAX_ATTEMPTS:
                        sleep(STAR_BONUS_POLL_INTERVAL_SECONDS)

                # No change means the attack did not register additional stars.
                # A confirmed increase without its expected chest/reward transition
                # is ambiguous and must not trigger another attack.
                if (
                    not progress_increased
                    and last_screen.state == PROGRESS_NOT_FULL
                    and getattr(last_screen, "filled_count", None)
                    == baseline_filled_count
                ):
                    log.info(
                        "[STAR BONUS] Progress remained unchanged after polling; "
                        "another bonus attack is required."
                    )
                    return last_screen

                if (
                    progress_increased
                    and last_screen.state == PROGRESS_NOT_FULL
                    and getattr(last_screen, "filled_count", None)
                    is not None
                    and baseline_filled_count is not None
                    and getattr(last_screen, "filled_count")
                    > baseline_filled_count
                ):
                    post_return_progress_increased = True
                    log.info(
                        "[STAR BONUS] Star progress increased without a "
                        "chest transition. Returning to normal farming."
                    )
                    return last_screen

                raise RuntimeError(
                    "Star Bonus registration did not reach a confirmed chest, "
                    "reward, or stable unchanged-progress state within the "
                    "polling window."
                )
            battle_result = battle_step(
                attack_result,
                resolve_post_return_screen,
            )

            battle_error = _validate_battle_result(battle_result)

            if battle_error:
                return stop(battle_error)

            attacks_completed += 1

            state = battle_result.verification_state
            screenshot_path = getattr(
                battle_result, "post_return_frame", None
            )
            if screenshot_path is None:
                screenshot_path = getattr(
                    battle_result, "post_return_screenshot", None
                )

            log.info(
                "[STAR BONUS] Attack %d resolved with state=%s.",
                attacks_completed,
                state,
            )

            if state == PROGRESS_NOT_FULL and post_return_progress_increased:
                return _result(
                    success=True,
                    completed=True,
                    attacks_completed=attacks_completed,
                    chests_opened=chests_opened,
                    reason=(
                        "Star Bonus progress increased and remains below "
                        "five stars; continuing normal farming."
                    ),
                    verification_state=HOME_VILLAGE_VERIFIED,
                )

            if state == "FIRST_CHEST":
                outcome = open_chest("FIRST_CHEST", screenshot_path)

                if outcome is not None:
                    return outcome

                _verify_home_village(verify_home_village)

                progress_screenshot = capture_current_screenshot(
                    "star_bonus_after_first_chest"
                )

                progress = detect_star_bonus_screen(
                    progress_screenshot,
                    project_dir,
                    home_village_verified=True,
                    threshold=threshold,
                )

                if progress.state == "SECOND_CHEST":
                    outcome = open_chest(
                        "SECOND_CHEST",
                        progress_screenshot,
                    )
                    if outcome is not None:
                        return outcome

                if progress.state == REWARD_STATE:
                    return claim_reward(progress_screenshot)

                if progress.state == PROGRESS_FULL:
                    return stop(
                        "Five-star progress is full, but the second chest "
                        "was not positively identified."
                    )

                if progress.state != PROGRESS_NOT_FULL:
                    return stop(
                        "Star Bonus progress is unknown after first chest."
                    )

            elif state == "SECOND_CHEST":
                outcome = open_chest("SECOND_CHEST", screenshot_path)
                if outcome is not None:
                    return outcome

            elif state == REWARD_STATE:
                return claim_reward(screenshot_path)

            elif state == PROGRESS_FULL:
                return stop(
                    "Five-star progress is full, but no second chest "
                    "or reward screen was identified."
                )

            elif state == PROGRESS_NOT_FULL:
                log.info(
                    "[STAR BONUS] Progress is not full. "
                    "Another bonus attack is required."
                )

            if (
                max_attacks is not None
                and attacks_completed >= max_attacks
            ):
                log.info(
                    "[STAR BONUS] Home Village attack allowance reached "
                    "(%d/%d); returning to the farming cycle.",
                    attacks_completed,
                    max_attacks,
                )
                return _result(
                    success=True,
                    completed=True,
                    attacks_completed=attacks_completed,
                    chests_opened=chests_opened,
                    reason=(
                        "Home Village attack allowance reached; "
                        "Star Bonus priority ended at verified Home Village."
                    ),
                    verification_state=HOME_VILLAGE_VERIFIED,
                )

    except (ScoutingLimitReached, DonationScreenRecoveryRequired) as exc:
        exc.completed_star_bonus_attacks = attacks_completed
        raise
    except WorkflowCancelled:
        raise
    except Exception as exc:
        return stop(
            f"{type(exc).__name__}: {exc}"
        )

