"""Centralized, read-only screen-state coordination."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STAR_BONUS_REWARD_STATES = frozenset({
    "FIRST_CHEST",
    "SECOND_CHEST",
    "REWARD_SCREEN",
})


@dataclass(frozen=True)
class ScreenStateResult:
    """Normalized screen classification and its supporting evidence."""

    state: str
    reason: str
    source: str
    score: float = 0.0
    template_name: str | None = None
    center: tuple[int, int] | None = None
    frame: Any = None


class PostReturnScreenCoordinator:
    """Classify post-return screens using existing vision detectors.

    This coordinator is deliberately read-only. It never taps, navigates,
    claims rewards, or treats an unknown screen as a verified Home Village.
    """

    def __init__(
        self,
        *,
        project_dir: str | Path,
        verify_home_village: Callable[[], Any],
        star_bonus_detector: Callable[..., Any] | None = None,
        log: Callable[[str], None] | None = None,
        threshold: float = 0.80,
    ) -> None:
        if not callable(verify_home_village):
            raise TypeError("verify_home_village must be callable")

        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be greater than 0 and at most 1")


        if star_bonus_detector is None:
            from vision.home_village.star_bonus_detection import (
                detect_star_bonus_screen,
            )
            star_bonus_detector = detect_star_bonus_screen

        self.project_dir = Path(project_dir)
        self.verify_home_village = verify_home_village
        self.star_bonus_detector = star_bonus_detector
        self.log = log or (lambda _message: None)
        self.threshold = threshold

    @staticmethod
    def _normalize(
        result: Any,
        source: str,
        frame: Any = None,
    ) -> ScreenStateResult:
        return ScreenStateResult(
            state=str(getattr(result, "state", "UNKNOWN")),
            reason=str(
                getattr(result, "reason", "No classification reason supplied.")
            ),
            source=source,
            score=float(getattr(result, "score", 0.0) or 0.0),
            template_name=getattr(result, "template_name", None),
            center=getattr(result, "center", None),
            frame=frame,
        )

    def classify_reward_screen(self, screenshot: Any) -> ScreenStateResult:
        """Identify Star Bonus reward screens without verifying Home Village.

        NO_REWARD_SCREEN does not establish that the current screen is Home Village.
        """
        star_bonus = self.star_bonus_detector(
            screenshot,
            self.project_dir,
            home_village_verified=False,
            threshold=self.threshold,
        )
        star_result = self._normalize(
            star_bonus, "STAR_BONUS", screenshot
        )

        if star_result.state in STAR_BONUS_REWARD_STATES:
            self.log(
                "[SCREEN STATE] Startup Star Bonus reward: "
                f"{star_result.state} "
                f"(score={star_result.score:.3f})"
            )
            return star_result

        return ScreenStateResult(
            state="NO_REWARD_SCREEN",
            reason="No Star Bonus reward screen was positively identified.",
            source="STARTUP_PREFLIGHT",
            frame=screenshot,
        )

    def resolve(self, screenshot: Any) -> ScreenStateResult:
        """Classify one screenshot, falling back to fresh Home Village checks."""

        star_bonus = self.star_bonus_detector(
            screenshot,
            self.project_dir,
            home_village_verified=False,
            threshold=self.threshold,
        )
        star_result = self._normalize(
            star_bonus, "STAR_BONUS", screenshot
        )

        if star_result.state in STAR_BONUS_REWARD_STATES:
            self.log(
                "[SCREEN STATE] Star Bonus reward: "
                f"{star_result.state} "
                f"(score={star_result.score:.3f})"
            )
            return star_result

        self.log(
            "[SCREEN STATE] No post-return Star Bonus reward screen identified; "
            "requesting independent Home Village verification."
        )

        verification = self.verify_home_village()
        home_result = self._normalize(
            verification, "HOME_VILLAGE", screenshot
        )

        self.log(
            "[SCREEN STATE] Home Village verification: "
            f"{home_result.state} ({home_result.reason})"
        )
        return home_result
