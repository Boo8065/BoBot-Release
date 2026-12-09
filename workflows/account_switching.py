"""Verified Supercell ID navigation and ordered account rotation."""

import logging
import time
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

from core.account_rotation import ACCOUNT_IDS
from core.lifecycle import WorkflowCancelled
from core.screen_state.popup_detector import detect_welcome_back_popup
from core.screen_state.popup_handler import dismiss_welcome_back_popup
from core.screenshot_capture import save_screenshot_diagnostic
from core.windows_ocr import read_lines
from vision.attack_flow_detection import detect_button_template
from workflows.builder_base_navigation import detect_home_village_combined


_REGIONS = {
    "settings": (1170, 31, 1360, 119),
    "settings_banner": (270, 130, 575, 213),
    "switch_arrows": (1017, 133, 1095, 211),
    "switch_title": (1070, 53, 1260, 112),
    "switch_brand": (172, 385, 550, 515),
    "switch_close": (24, 31, 82, 87),
    "profile_close": (1360, 30, 1440, 111),
}
_HOME_PLAYER_NAME = (151, 66, 440, 105)
_HOME_NAME_FUZZY_MIN_SCORE = 0.88
_HOME_NAME_FUZZY_MIN_MARGIN = 0.15
_HOME_NAME_FUZZY_MIN_VARIANT_VOTES = 2


def _read_home_village_account(crop, roster):
    """Match the Home Village label against the full known roster."""
    names = {slot: name.casefold() for slot, name in roster.items()}
    if not names:
        return None

    def normalize(value):
        return " ".join(value.casefold().split()).replace("0", "o")

    def read(image):
        return {line["text"].strip().casefold() for line in read_lines(image)}

    letters = np.where(crop.min(axis=2) > 205, 0, 255).astype(np.uint8)
    primary = cv2.resize(letters, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(crop, 5, 5, 7, 7, cv2.BORDER_REPLICATE)
    color = cv2.resize(padded, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    high_contrast = np.where(crop.min(axis=2) > 220, 0, 255).astype(np.uint8)
    high_contrast = cv2.resize(high_contrast, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    high_contrast = cv2.copyMakeBorder(high_contrast, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255)
    labels = set()
    fuzzy_votes = Counter()
    fuzzy_evidence = {}
    seen_fuzzy_labels = set()
    for image in (primary, color, high_contrast):
        candidates = read(image)
        exact = [slot for slot, name in names.items() if name in candidates]
        if exact:
            if len(exact) != 1:
                return None
            equivalent = normalize(names[exact[0]])
            confusable = [
                slot for slot, name in names.items()
                if normalize(name).replace("i", "l") == equivalent.replace("i", "l")
            ]
            return exact[0] if confusable == exact else None
        labels.update(candidates)

        variant_matches = {}
        for label in candidates:
            normalized_label = normalize(label)
            if normalized_label in seen_fuzzy_labels:
                continue
            seen_fuzzy_labels.add(normalized_label)
            ranked = sorted(
                (
                    SequenceMatcher(
                        None, normalized_label, normalize(name), autojunk=False
                    ).ratio(),
                    slot,
                )
                for slot, name in names.items()
            )
            ranked.reverse()
            if not ranked:
                continue
            best_score, best_slot = ranked[0]
            next_score = ranked[1][0] if len(ranked) > 1 else 0.0
            margin = best_score - next_score
            if (
                best_score >= _HOME_NAME_FUZZY_MIN_SCORE
                and margin >= _HOME_NAME_FUZZY_MIN_MARGIN
            ):
                previous = variant_matches.get(best_slot)
                if previous is None or best_score > previous[0]:
                    variant_matches[best_slot] = (best_score, margin)

        # Repeated OCR text across preprocessing variants is not independent
        # corroboration; count only distinct OCR readings as fuzzy votes.
        if len(variant_matches) == 1:
            slot, evidence = next(iter(variant_matches.items()))
            fuzzy_votes[slot] += 1
            fuzzy_evidence.setdefault(slot, []).append(evidence)

    # The game font can cause WinRT OCR to report a letter O as a zero.
    # Preserve exact account identities and reject collisions across the roster.
    lookalikes = {normalize(label) for label in labels}
    matches = [slot for slot, name in names.items() if normalize(name) in lookalikes]
    if len(matches) == 1:
        return matches[0]
    if matches:
        return None

    ranked_votes = fuzzy_votes.most_common()
    if (
        ranked_votes
        and ranked_votes[0][1] >= _HOME_NAME_FUZZY_MIN_VARIANT_VOTES
        and (len(ranked_votes) == 1 or ranked_votes[0][1] > ranked_votes[1][1])
    ):
        slot = ranked_votes[0][0]
        evidence = fuzzy_evidence[slot]
        score = min(item[0] for item in evidence)
        margin = min(item[1] for item in evidence)
        logging.info(
            "[ACCOUNT SWITCH] OCR approximate name match verified %s "
            "(min_score=%.3f min_margin=%.3f variants=%d).",
            slot, score, margin, len(evidence),
        )
        return slot
    return None


def _read_switch_rows_with_gaps(frame, read=read_lines):
    """Return card positions and any row labels OCR could read in this frame."""
    white = frame[:, 1300].min(axis=1) >= 248
    starts = np.flatnonzero(white & ~np.r_[False, white[:-1]])
    ends = np.flatnonzero(white & ~np.r_[white[1:], False]) + 1
    tops = [
        int(start) for start, end in zip(starts, ends)
        if end - start >= 100 or (start == 0 and end - start >= 30)
    ]
    if len(tops) > 1 and tops[0] == 0:
        tops[0] = tops[1] - 161
    if any(not 156 <= second - first <= 166 for first, second in zip(tops, tops[1:])):
        return None
    if not tops or tops[0] + 51 < 0 or tops[-1] + 87 > frame.shape[0]:
        return None
    labels = [frame[top + 51:top + 87, 924:1430] for top in tops]
    sheet = np.vstack([
        np.pad(label, ((0, 16), (8, 8), (0, 0)), constant_values=255)
        for label in labels
    ])
    lines = read(sheet)
    rows = {}
    for index, top in enumerate(tops):
        names = [line["text"].strip() for line in lines if int(line["top"]) // 52 == index]
        if len(names) == 1 and names[0]:
            rows[index] = (names[0], (1300, top + 75))
    # The stacked pass is faster, but WinRT OCR can skip a low-contrast name
    # while reading adjacent cards. Retry only missing rows in isolation at a
    # larger scale; this catches short/light labels without multiplying OCR
    # work for rows already read successfully.
    for index, top in enumerate(tops):
        if index in rows:
            continue
        label = frame[top + 51:top + 87, 924:1430]
        enlarged = cv2.resize(label, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        names = [line["text"].strip() for line in read(enlarged) if line["text"].strip()]
        if len(names) == 1:
            rows[index] = (names[0], (1300, top + 75))
    return tuple(tops), rows


def read_switch_rows(frame, read=read_lines):
    """Locate the card backgrounds and read every visible village label."""
    result = _read_switch_rows_with_gaps(frame, read)
    if result is None:
        return None
    tops, rows = result
    if len(rows) != len(tops):
        return None
    return tuple(rows[index] for index in range(len(tops)))


class AccountVerificationRequired(RuntimeError):
    """Home Village was reached without confirming the expected account."""


class AccountSwitcher:
    def __init__(self, *, project_dir, profiles_root, capture, tap, swipe_up,
                 verify_home, cancel_check, sleep=time.sleep, screenshots_dir=None,
                 capture_switch_list=None):
        self.project = Path(project_dir)
        self.assets = self.project / "assets" / "account_switch"
        self.profiles = Path(profiles_root)
        self.screenshots = Path(screenshots_dir) if screenshots_dir else self.project / "screenshots"
        self.capture = capture
        self.capture_switch_list = capture_switch_list
        self.tap = tap
        self.swipe_up = swipe_up
        self.verify_home = verify_home
        self.cancel_check = cancel_check
        self.sleep = sleep
        self.account_names = {}

    def _check_cancelled(self):
        if self.cancel_check():
            raise WorkflowCancelled("Account switching cancelled.")

    def _tap(self, point):
        self._check_cancelled()
        self.tap(*point)

    def _match(self, frame, name, *, path=None, region=None, threshold=0.88):
        result = detect_button_template(
            frame, path or self.assets / f"{name}.png", threshold,
            roi=region or _REGIONS[name],
        )
        return result.center if result.found else None

    def _wait(self, label, detect, *, timeout=12.0):
        deadline = time.monotonic() + timeout
        previous = None
        while time.monotonic() < deadline:
            self._check_cancelled()
            if self.capture_switch_list and label.startswith("switch_") and label != "switch_arrows":
                frame = self.capture_switch_list()
            else:
                frame = self.capture(label)
            match = detect(frame)
            if match is not None and match == previous:
                return match
            previous = match
            wait = deadline - time.monotonic()
            if wait > 0:
                self.sleep(min(0.5, wait))
        return None

    def _save_switch_trace_frame(self, frame, label):
        if not isinstance(frame, np.ndarray):
            return
        path = self.screenshots / "debug" / f"switch_title_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
        try:
            save_screenshot_diagnostic(frame, path)
            logging.warning("[ACCOUNT SWITCH] Saved Switch ID diagnostic frame to %s", path)
        except (OSError, RuntimeError, ValueError):
            logging.exception("[ACCOUNT SWITCH] Could not save Switch ID diagnostic frame.")

    def _save_roster_trace_frame(self, frame, label):
        if not isinstance(frame, np.ndarray):
            return
        path = self.screenshots / "debug" / f"switch_roster_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
        try:
            save_screenshot_diagnostic(frame, path)
            logging.warning("[ACCOUNT SWITCH] Saved Switch ID roster diagnostic frame to %s", path)
        except (OSError, RuntimeError, ValueError):
            logging.exception("[ACCOUNT SWITCH] Could not save Switch ID roster diagnostic frame.")

    def _control(self, name, *, observe_frame=None):
        last_frame = None

        def detect(frame):
            nonlocal last_frame
            last_frame = frame
            if observe_frame is not None:
                observe_frame(frame)
            return self._match(frame, name)

        point = self._wait(name, detect)
        if point is None:
            if name == "switch_title":
                self._save_switch_trace_frame(last_frame, "unverified")
            raise RuntimeError(f"Account switching could not verify {name}.")
        return point

    def _open_settings(self):
        self.verify_home()
        # Home Village verification already anchors the top-left profile control.
        self._tap((85, 100))
        self._tap(self._control("settings"))
        self._control("settings_banner")

    def name_reference_path(self, account):
        return self.profiles / account / "switch_home_name.png"

    def validate_registration(self, accounts):
        references = set()
        for account in accounts:
            path = self.name_reference_path(account)
            if not path.is_file():
                if self.account_names.get(account):
                    continue
                raise RuntimeError(f"Missing account verification image for {account}: {path}")
            reference = path.read_bytes()
            if reference in references:
                raise RuntimeError(f"Duplicate account verification image for {account}: {path}")
            references.add(reference)

    def verify_account(self, accounts):
        """Identify the loaded village by its upper-left name on two fresh frames."""

        def verify_home_for_account_identity():
            try:
                self.verify_home()
            except AccountVerificationRequired:
                raise
            except RuntimeError as exc:
                raise AccountVerificationRequired(
                    "Home Village could not be verified during account identity verification."
                ) from exc

        verify_home_for_account_identity()
        popup_tapped = False
        home_needs_verification = False
        latest_frame = None

        def identify(frame):
            nonlocal popup_tapped, home_needs_verification, latest_frame
            latest_frame = frame
            popup = detect_welcome_back_popup(frame, project_dir=self.project)
            if popup.error:
                return None
            if popup.found:
                if not popup_tapped:
                    result = dismiss_welcome_back_popup(
                        frame,
                        project_dir=self.project,
                        capture_screenshot_frame=self.capture,
                        tap=self.tap,
                        cancel_check=self.cancel_check,
                        log=logging.info,
                    )
                    popup_tapped = result.tap_dispatched
                    home_needs_verification = popup_tapped
                return None
            if home_needs_verification:
                verify_home_for_account_identity()
                home_needs_verification = False
                return None
            missing = [account for account in accounts if not self.name_reference_path(account).is_file()]
            matches = [
                account for account in accounts
                if account not in missing and self._match(
                    frame, account, path=self.name_reference_path(account),
                    region=_HOME_PLAYER_NAME, threshold=0.95,
                ) is not None
            ]
            if missing:
                left, top, right, bottom = _HOME_PLAYER_NAME
                crop = frame[top:bottom, left:right]
                matched = _read_home_village_account(crop, self.account_names)
                if matched in missing:
                    matches.append(matched)
            return matches[0] if len(matches) == 1 else None

        account = self._wait("account_home_name", identify, timeout=15.0)
        if account is None:
            if isinstance(latest_frame, np.ndarray):
                path = self.screenshots / "debug" / f"account_name_unverified_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
                try:
                    save_screenshot_diagnostic(latest_frame, path)
                    logging.warning("[ACCOUNT SWITCH] Saved the unverified Home Village frame to %s", path)
                except (OSError, RuntimeError, ValueError):
                    logging.exception("[ACCOUNT SWITCH] Could not save the unverified Home Village frame.")
            raise AccountVerificationRequired("Could not verify a unique account name on Home Village.")
        logging.info("[ACCOUNT SWITCH] Verified %s by its Home Village name.", account)
        return account

    def capture_name_reference(self, name):
        """Capture the visible name for operator-confirmed first-time registration."""
        self.verify_home()
        self._check_cancelled()
        frame = self.capture("account_name_reference")
        left, top, right, bottom = _HOME_PLAYER_NAME
        right = min(right, left + 18 * len(name) + 16)
        return frame[top + 4:bottom - 3, left:right].copy()

    def _open_switch_list(self):
        self._open_settings()
        before = None
        after = []

        def retain_before(frame):
            nonlocal before
            before = frame

        def retain_after(frame):
            if len(after) < 3:
                after.append(frame)

        point = self._control("switch_arrows", observe_frame=retain_before)
        self._tap(point)
        logging.info("[ACCOUNT SWITCH] Tapped the Switch ID arrows once at %s.", point)
        try:
            self._control("switch_title", observe_frame=retain_after)
        except WorkflowCancelled:
            raise
        except RuntimeError:
            self._save_switch_trace_frame(before, "before_tap")
            for number, frame in enumerate(after, 1):
                self._save_switch_trace_frame(frame, f"after_tap_{number}")
            raise

    def scan_roster(self, *, discover=False):
        """Read and order Switch ID rows using layout and OCR, without personal templates."""
        self._open_switch_list()
        try:
            roster = self._discover_names()
            self.account_names = dict(roster)
            return roster if discover else tuple(roster)
        finally:
            self._tap(self._control("switch_close"))

            def destination(frame):
                if self._match(frame, "settings_banner") is not None:
                    return "settings"
                if detect_home_village_combined(frame).state == "HOME_VILLAGE_CANDIDATE":
                    return "home"
                return None

            closed_to = self._wait("switch_roster_return", destination)
            if closed_to == "settings":
                self._tap(self._control("profile_close"))
            self.verify_home()

    def _wait_for_roster_rows(self, label, *, timeout=12.0):
        """Aggregate row OCR across fresh frames, allowing intermittent missed labels."""
        deadline = time.monotonic() + timeout
        layout = None
        votes = []
        spellings = []
        latest_frame = None
        while time.monotonic() < deadline:
            self._check_cancelled()
            if self.capture_switch_list and label.startswith("switch_"):
                frame = self.capture_switch_list()
            else:
                frame = self.capture(label)
            latest_frame = frame
            if self._match(frame, "switch_brand") is not None:
                parsed = _read_switch_rows_with_gaps(frame)
                if parsed is not None:
                    tops, rows = parsed
                    valid_layout = (
                        1 <= len(tops) <= len(ACCOUNT_IDS)
                        and (label != "switch_roster_top" or 140 <= tops[0] <= 155)
                    )
                    if valid_layout:
                        if tuple(tops) != layout:
                            layout = tuple(tops)
                            votes = [Counter() for _ in tops]
                            spellings = [{} for _ in tops]
                        for index, (name, _point) in rows.items():
                            normalized = " ".join(name.casefold().split())
                            votes[index][normalized] += 1
                            spellings[index].setdefault(normalized, name)

                        confirmed = []
                        for index, counts in enumerate(votes):
                            ranked = counts.most_common(2)
                            if not ranked or ranked[0][1] < 2:
                                break
                            if len(ranked) > 1 and ranked[0][1] <= ranked[1][1]:
                                break
                            confirmed.append((spellings[index][ranked[0][0]], (1300, tops[index] + 75)))
                        if len(confirmed) == len(tops):
                            return tuple(confirmed)
            remaining = deadline - time.monotonic()
            if remaining > 0:
                self.sleep(min(0.5, remaining))

        stable_rows = 0
        if votes:
            stable_rows = sum(
                bool(counts) and counts.most_common(1)[0][1] >= 2
                and (len(counts) == 1 or counts.most_common(2)[0][1] > counts.most_common(2)[1][1])
                for counts in votes
            )
        logging.warning(
            "[ACCOUNT SWITCH] Roster OCR did not stabilize: stage=%s visible_rows=%s stable_rows=%s",
            label, len(votes), stable_rows,
        )
        self._save_roster_trace_frame(latest_frame, f"{label}_unverified")
        return None

    def _discover_names(self):
        top = self._wait_for_roster_rows("switch_roster_top")
        if not top:
            raise RuntimeError("Could not verify the top of the Switch ID roster.")
        self._check_cancelled()
        self.swipe_up()
        bottom = self._wait_for_roster_rows("switch_roster_scrolled")
        if not bottom:
            raise RuntimeError("Could not read the scrolled Switch ID roster.")
        first = tuple(name for name, _ in top)
        last = tuple(name for name, _ in bottom)
        normalize = lambda name: " ".join(name.casefold().split())
        first_normalized = tuple(normalize(name) for name in first)
        last_normalized = tuple(normalize(name) for name in last)
        overlap = next(
            (size for size in range(min(len(first), len(last)), 0, -1)
             if first_normalized[-size:] == last_normalized[:size]), 0,
        )
        names = (*first, *last[overlap:])
        if (not overlap or len(names) > len(ACCOUNT_IDS)
                or len({normalize(name) for name in names}) != len(names)):
            raise RuntimeError("Could not verify a unique Switch ID roster of up to six villages.")
        if top == bottom and top[-1][1][1] > 810:
            raise RuntimeError("The Switch ID list did not scroll far enough to verify all accounts.")
        return dict(zip(ACCOUNT_IDS, names))

    def select_account(self, target, *, before_account_tap):
        """Tap a verified Switch ID row once, leaving identity verification to the caller."""
        if target not in self.account_names:
            self.account_names.update(self.scan_roster(discover=True))
        if target not in self.account_names:
            raise RuntimeError(f"The Switch ID roster did not contain {target}.")
        self._open_switch_list()

        def target_row(frame):
            if self._match(frame, "switch_brand") is None:
                return None
            if target in self.account_names:
                rows = read_switch_rows(frame) or ()
                matches = [point for name, point in rows
                           if name.casefold() == self.account_names[target].casefold()]
                return matches[0] if len(matches) == 1 else None
            return None

        point = self._wait("switch_account_row", target_row, timeout=4.0)
        if point is None:
            self._control("switch_brand")
            self._check_cancelled()
            self.swipe_up()
            point = self._wait("switch_scrolled_row", target_row)
        if point is None:
            raise RuntimeError(f"Could not verify the Switch ID row for {target}.")

        self._check_cancelled()
        before_account_tap()
        self._tap(point)

    def switch(self, target, *, identity_accounts, before_account_tap):
        self.select_account(target, before_account_tap=before_account_tap)
        if self.verify_account(identity_accounts) != target:
            raise AccountVerificationRequired(f"The loaded account could not be verified as {target}.")
