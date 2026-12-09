from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from workflows.star_bonus.chest_handler import handle_star_bonus_chest
from workflows.star_bonus.claim_handler import claim_star_bonus_reward

HOME_VILLAGE_STATE = "HOME_VILLAGE_CANDIDATE"

STAR_BONUS_STATES = frozenset({
    "FIRST_CHEST",
    "SECOND_CHEST",
    "REWARD_SCREEN",
})


@dataclass(frozen=True)
class PostBattleRewardsResult:
    success: bool
    resulting_state: str
    star_bonus_handled: bool
    reason: str


def _require_success(result: Any, description: str):
    if result is None or not getattr(result, "success", False):
        raise RuntimeError(f"{description} did not complete successfully.")

    frame = getattr(result, "screenshot_frame", None)
    if frame is not None:
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.size == 0
            or frame.ndim not in (2, 3)
            or (frame.ndim == 3 and frame.shape[2] not in (3, 4))
        ):
            raise RuntimeError(
                f"{description} returned an invalid screenshot frame."
            )
        return frame

    screenshot = getattr(result, "screenshot_path", None)
    if not screenshot:
        raise RuntimeError(
            f"{description} returned no resulting screenshot."
        )

    path = Path(screenshot)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(
            f"{description} returned a missing or empty screenshot: {path}"
        )
    return path


def _claim_star_bonus_and_resolve_second_chest(
    *,
    project_dir,
    screenshot_path,
    tap,
    capture_screenshot,
    verify_home_village,
    sleep,
    log,
    threshold,
    capture_screenshot_frame=None,
) -> tuple[str, bool]:
    """Claim a Star Bonus reward and resolve its second chest if required."""
    frame_capture_kwargs = (
        {"capture_screenshot_frame": capture_screenshot_frame}
        if capture_screenshot_frame is not None
        else {}
    )

    claim = claim_star_bonus_reward(
        project_dir=project_dir,
        screenshot_path=screenshot_path,
        tap=tap,
        capture_screenshot=capture_screenshot,
        verify_home_village=verify_home_village,
        sleep=sleep,
        log=log,
        threshold=threshold,
        **frame_capture_kwargs,
    )
    claim_screenshot = _require_success(claim, "Star Bonus reward claim")

    if claim.resulting_state == HOME_VILLAGE_STATE:
        return HOME_VILLAGE_STATE, True

    if claim.resulting_state != "SECOND_CHEST":
        raise RuntimeError(
            "Star Bonus claim returned an unexpected state: "
            f"{claim.resulting_state!r}"
        )

    chest = handle_star_bonus_chest(
        project_dir=project_dir,
        screenshot_path=claim_screenshot,
        tap=tap,
        capture_screenshot=capture_screenshot,
        verify_home_village=verify_home_village,
        sleep=sleep,
        log=log,
        threshold=threshold,
        **frame_capture_kwargs,
    )
    _require_success(chest, "Post-claim second Star Bonus chest")

    if chest.chest_type != "SECOND_CHEST":
        raise RuntimeError(
            "Post-claim chest handler returned an unexpected chest type: "
            f"{chest.chest_type!r}"
        )

    if chest.resulting_state != HOME_VILLAGE_STATE:
        raise RuntimeError(
            "The second chest was opened after Claim, but Home Village "
            "was not verified after Continue. "
            f"Resulting state: {chest.resulting_state!r}"
        )

    log(
        "[STAR BONUS] Claim completed; second chest opened, "
        "Continue completed, and Home Village verified."
    )
    return HOME_VILLAGE_STATE, True


def _handle_star_bonus(
    *,
    project_dir,
    initial_state: str,
    screenshot_path,
    tap,
    capture_screenshot,
    verify_home_village,
    sleep,
    log,
    threshold,
    capture_screenshot_frame=None,
) -> tuple[str, bool]:
    frame_capture_kwargs = (
        {"capture_screenshot_frame": capture_screenshot_frame}
        if capture_screenshot_frame is not None
        else {}
    )
    state = initial_state
    screenshot = screenshot_path
    handled = False

    if state == HOME_VILLAGE_STATE:
        return HOME_VILLAGE_STATE, handled

    if state == "REWARD_SCREEN":
        return _claim_star_bonus_and_resolve_second_chest(
            project_dir=project_dir,
            screenshot_path=screenshot,
            tap=tap,
            capture_screenshot=capture_screenshot,
            verify_home_village=verify_home_village,
            sleep=sleep,
            log=log,
            threshold=threshold,
            **frame_capture_kwargs,
        )

    if state not in ("FIRST_CHEST", "SECOND_CHEST"):
        raise RuntimeError(
            f"Unexpected Star Bonus starting state: {state!r}"
        )

    chest = handle_star_bonus_chest(
        project_dir=project_dir,
        screenshot_path=screenshot,
        tap=tap,
        capture_screenshot=capture_screenshot,
        verify_home_village=verify_home_village,
        sleep=sleep,
        log=log,
        threshold=threshold,
        **frame_capture_kwargs,
    )
    screenshot = _require_success(chest, "Star Bonus chest handling")
    handled = True

    state = chest.resulting_state

    if state == HOME_VILLAGE_STATE:
        return HOME_VILLAGE_STATE, handled

    if state == "FIRST_CHEST":
        raise RuntimeError(
            "Star Bonus Continue returned FIRST_CHEST unexpectedly."
        )

    if state == "SECOND_CHEST":
        if chest.chest_type != "FIRST_CHEST":
            raise RuntimeError(
                "Star Bonus returned a second chest after opening "
                "a chest other than FIRST_CHEST."
            )

        second = handle_star_bonus_chest(
            project_dir=project_dir,
            screenshot_path=screenshot,
            tap=tap,
            capture_screenshot=capture_screenshot,
            verify_home_village=verify_home_village,
            sleep=sleep,
            log=log,
            threshold=threshold,
            **frame_capture_kwargs,
        )
        screenshot = _require_success(
            second, "Second Star Bonus chest handling"
        )
        state = second.resulting_state

        if state == HOME_VILLAGE_STATE:
            return HOME_VILLAGE_STATE, handled

        if state != "REWARD_SCREEN":
            raise RuntimeError(
                "Second Star Bonus chest did not lead to the expected "
                f"reward screen or verified Home Village: {state!r}"
            )

    if state == "REWARD_SCREEN":
        return _claim_star_bonus_and_resolve_second_chest(
            project_dir=project_dir,
            screenshot_path=screenshot,
            tap=tap,
            capture_screenshot=capture_screenshot,
            verify_home_village=verify_home_village,
            sleep=sleep,
            log=log,
            threshold=threshold,
            **frame_capture_kwargs,
        )

    raise RuntimeError(
        f"Unexpected Star Bonus transition result: {state!r}"
    )


def handle_post_battle_rewards(
    *,
    project_dir: str | Path,
    screenshot_path,
    initial_state: str,
    tap: Callable[[int, int], Any],
    capture_screenshot: Callable[[str], str | Path],
    verify_home_village: Callable[[], Any],
    sleep: Callable[[float], None],
    log: Callable[[str], None] | None = None,
    threshold: float = 0.80,
    capture_screenshot_frame: Callable[..., np.ndarray] | None = None,
) -> PostBattleRewardsResult:
    """Resolve Star Bonus rewards and require verified Home Village."""

    emit = log or (lambda _message: None)
    project_dir = Path(project_dir)

    if isinstance(screenshot_path, np.ndarray):
        if (
            screenshot_path.dtype != np.uint8
            or screenshot_path.size == 0
            or screenshot_path.ndim not in (2, 3)
            or (
                screenshot_path.ndim == 3
                and screenshot_path.shape[2] not in (3, 4)
            )
        ):
            raise RuntimeError("Post-battle screenshot frame is invalid.")
        screenshot = screenshot_path
    else:
        screenshot = Path(screenshot_path)
        if not screenshot.is_file() or screenshot.stat().st_size == 0:
            raise RuntimeError(
                f"Post-battle screenshot is missing or empty: {screenshot}"
            )

    frame_capture_kwargs = (
        {"capture_screenshot_frame": capture_screenshot_frame}
        if capture_screenshot_frame is not None
        else {}
    )

    star_bonus_handled = False
    state = initial_state

    if state in STAR_BONUS_STATES:
        state, star_bonus_handled = _handle_star_bonus(
            project_dir=project_dir,
            initial_state=state,
            screenshot_path=screenshot,
            tap=tap,
            capture_screenshot=capture_screenshot,
            verify_home_village=verify_home_village,
            sleep=sleep,
            log=emit,
            threshold=threshold,
            **frame_capture_kwargs,
        )
    elif state != HOME_VILLAGE_STATE:
        raise RuntimeError(
            f"Unexpected post-battle reward state: {state!r}"
        )

    if state != HOME_VILLAGE_STATE:
        raise RuntimeError(
            "Post-battle rewards did not finish at verified Home Village."
        )

    emit(
        "[POST-BATTLE REWARDS] Complete. "
        f"Star Bonus handled={star_bonus_handled}; "
        "Home Village verified."
    )

    return PostBattleRewardsResult(
        success=True,
        resulting_state=HOME_VILLAGE_STATE,
        star_bonus_handled=star_bonus_handled,
        reason="Post-battle reward sequence completed at verified Home Village.",
    )
