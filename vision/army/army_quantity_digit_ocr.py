"""OCR for army-bar quantity badges using the repository's generic digit templates."""
from dataclasses import dataclass

import numpy as np

from vision.common.digit_ocr import _best_confident_split, _match, _segment


@dataclass(frozen=True)
class ArmyQuantityOCRResult:
    count: int | None
    digit_scores: tuple[float, ...]
    reason: str

    @property
    def accepted(self) -> bool:
        return self.count is not None


def read_army_quantity_badge(
    badge_image,
    *,
    threshold: int = 210,
    min_score: float = 0.70,
    max_count: int = 99,
) -> ArmyQuantityOCRResult:
    """Read the digits after the x prefix in a 58x42 BGR badge crop.

    This is an offline experimental reader. It does not capture screenshots,
    tap controls, or interact with deployment.
    """
    if badge_image is None:
        return ArmyQuantityOCRResult(None, (), "missing_image")

    if not isinstance(badge_image, np.ndarray):
        return ArmyQuantityOCRResult(None, (), "invalid_image_type")

    if badge_image.shape[:2] != (42, 58):
        return ArmyQuantityOCRResult(None, (), "invalid_badge_dimensions")

    if badge_image.ndim != 3 or badge_image.shape[2] != 3:
        return ArmyQuantityOCRResult(None, (), "expected_bgr_image")

    if not 0 <= threshold <= 255:
        return ArmyQuantityOCRResult(None, (), "invalid_threshold")

    if not 0.0 <= min_score <= 1.0:
        return ArmyQuantityOCRResult(None, (), "invalid_min_score")

    if max_count < 1:
        return ArmyQuantityOCRResult(None, (), "invalid_max_count")

    # The offline experiment's best region was the full badge's upper 30 px.
    digit_region = badge_image[0:30, :]
    glyphs = _segment(digit_region, thr=threshold)

    # The x prefix is the first segmented glyph; retain only the digits after it.
    if len(glyphs) not in (2, 3):
        fallback = _read_connected_quantity(badge_image, min_score=min_score)
        if fallback is not None:
            return fallback
        return ArmyQuantityOCRResult(
            None, (), f"unexpected_glyph_count:{len(glyphs)}"
        )

    digit_glyphs = glyphs[1:]
    if len(digit_glyphs) not in (1, 2):
        return ArmyQuantityOCRResult(None, (), "invalid_digit_count")

    digits = []
    scores = []

    for glyph in digit_glyphs:
        matched_digit, score = _match(glyph)

        if matched_digit is None:
            return ArmyQuantityOCRResult(
                None, tuple(scores), "digit_not_matched"
            )

        try:
            digit = int(matched_digit)
            score = float(score)
        except (TypeError, ValueError):
            return ArmyQuantityOCRResult(
                None, tuple(scores), "invalid_match_result"
            )

        if not 0 <= digit <= 9:
            return ArmyQuantityOCRResult(
                None, tuple(scores), "invalid_digit"
            )

        scores.append(score)

        if not np.isfinite(score) or score < min_score:
            return ArmyQuantityOCRResult(
                None, tuple(scores), "digit_confidence_below_threshold"
            )

        digits.append(str(digit))

    count = int("".join(digits))

    if not 1 <= count <= max_count:
        return ArmyQuantityOCRResult(
            None, tuple(scores), "quantity_out_of_range"
        )

    return ArmyQuantityOCRResult(count, tuple(scores), "recognized")


def _read_connected_quantity(
    badge_image,
    *,
    min_score: float,
) -> ArmyQuantityOCRResult | None:
    """Read a badge where its x-prefix and digits touch in the rendered UI.

    Some active Home Village cards render the x-prefix and the count as one
    connected white glyph. Try a narrow range of prefix crops and high-contrast
    thresholds, then accept only a strong consensus across independent crops.
    This uses the existing generic digit templates; it needs no troop icons.
    """
    from collections import Counter
    from math import ceil

    digit_region = badge_image[0:30, :]
    prefix_cuts = range(10, 15)
    thresholds = (250, 252, 254)
    readings: list[tuple[int, tuple[float, ...]]] = []

    for prefix_cut in prefix_cuts:
        for candidate_threshold in thresholds:
            glyphs = _segment(
                digit_region[:, prefix_cut:],
                thr=candidate_threshold,
            )
            if not glyphs or len(glyphs) > 2:
                continue

            digits: list[str] = []
            scores: list[float] = []
            valid = True

            for glyph in glyphs:
                if glyph.shape[1] > 1.4 * glyph.shape[0]:
                    split = _best_confident_split(
                        glyph,
                        min_score=min_score,
                        min_margin=None,
                    )
                    if split is None:
                        valid = False
                        break
                    digits.extend(str(digit) for digit in split)
                    # _best_confident_split enforces min_score for both digits.
                    scores.extend((min_score, min_score))
                else:
                    digit, score = _match(glyph)
                    if (
                        digit is None
                        or not np.isfinite(score)
                        or score < min_score
                    ):
                        valid = False
                        break
                    digits.append(str(int(digit)))
                    scores.append(float(score))

            if not valid or len(digits) not in (1, 2):
                continue

            count = int("".join(digits))
            if 1 <= count <= 99:
                readings.append((count, tuple(scores)))

    if not readings:
        return None

    counts = Counter(count for count, _ in readings)
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None

    count, votes = ranked[0]
    required_votes = max(2, ceil(len(readings) * 0.65))
    if votes < required_votes:
        return None

    scores = next(scores for value, scores in readings if value == count)
    return ArmyQuantityOCRResult(
        count,
        scores,
        f"connected_digit_consensus:{votes}/{len(readings)}",
    )
