"""Verified Supercell ID navigation and ordered account rotation."""

import logging
import inspect
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core.state.account_rotation import ACCOUNT_IDS
from core.runtime.lifecycle import WorkflowCancelled
from core.screen_state.popup_detector import detect_welcome_back_popup
from core.screen_state.popup_handler import dismiss_welcome_back_popup
from core.screenshot.screenshot_capture import save_screenshot_diagnostic
from core.ocr.windows_ocr import read_lines
from vision.account.name_shape import (
    OCR_CUTOFFS,
    SHAPE_MIN_SCORE,
    extract_name_shape,
    load_name_shape,
    match_name_shape,
    save_name_shape,
    shapes_agree,
    trimmed_ocr_image,
)
from vision.home_village.attack_flow_detection import detect_button_template
from workflows.builder_base.builder_base_navigation import detect_home_village_combined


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
# Smallest time budget worth handing to one ADB screenshot capture.
_MIN_CAPTURE_SECONDS = 1.5
# A roster name of at least this many letters may match an OCR reading that
# differs by one letter; shorter names must be read exactly.
_HOME_NAME_FUZZY_MIN_LETTERS = 5
# Each account verification gets this long for the Home Village check, and
# then this long again for the name check.
_HOME_VERIFY_SECONDS = 15.0
_NAME_VERIFY_SECONDS = 15.0


def _normalize_name(value):
    """Compare names without case, spaces, or punctuation; read 0 as O."""
    text = value.casefold().replace("0", "o")
    return "".join(character for character in text if character.isalnum())


def _within_one_edit(first, second):
    """Return True when the strings differ by at most one letter."""
    if first == second:
        return True
    if abs(len(first) - len(second)) > 1:
        return False
    if len(first) > len(second):
        first, second = second, first
    index = 0
    while index < len(first) and first[index] == second[index]:
        index += 1
    if len(first) == len(second):
        return first[index + 1:] == second[index + 1:]
    return first[index:] == second[index + 1:]


def _home_name_ocr_images(crop):
    """OCR versions of the name crop, the name-only trims first."""
    images = []
    for cutoff in OCR_CUTOFFS:
        trimmed = trimmed_ocr_image(crop, cutoff)
        if trimmed is not None:
            images.append((f"trimmed_{cutoff}", trimmed))
    letters = np.where(crop.min(axis=2) > 205, 0, 255).astype(np.uint8)
    primary = cv2.resize(letters, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    images.append(("primary", primary))
    # Keep the full name width while excluding the rows above and below its text.
    # This reduces background clutter without accepting a cropped name prefix.
    name_line = crop[5:-4]
    padded = cv2.copyMakeBorder(name_line, 5, 5, 7, 7, cv2.BORDER_REPLICATE)
    images.append(
        ("color", cv2.resize(padded, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
    )
    high_contrast = np.where(crop.min(axis=2) > 220, 0, 255).astype(np.uint8)
    high_contrast = cv2.resize(high_contrast, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    high_contrast = cv2.copyMakeBorder(high_contrast, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255)
    images.append(("high_contrast", high_contrast))
    return images


def _read_home_village_account(crop, roster, *, deadline=None, monotonic=time.monotonic,
                               report=None):
    """Match the Home Village label against the full known roster.

    ``report``, when given, receives what each OCR version read.
    """
    names = {slot: _normalize_name(name) for slot, name in roster.items()}
    names = {slot: name for slot, name in names.items() if name}
    if not names:
        return None

    def read(image):
        timeout_seconds = 15.0
        if deadline is not None:
            timeout_seconds = deadline - monotonic()
            if timeout_seconds <= 0:
                raise TimeoutError("Account name verification deadline expired before OCR started.")
        lines = read_lines(image, timeout_seconds=timeout_seconds)
        return [line["text"].strip() for line in lines]

    near_matches = set()
    for label, image in _home_name_ocr_images(crop):
        texts = read(image)
        if report is not None:
            report[label] = texts
        candidates = {_normalize_name(text) for text in texts} - {""}
        exact = [slot for slot, name in names.items() if name in candidates]
        if exact:
            if len(exact) != 1:
                return None
            # The game font can make I and l look alike; refuse a reading that
            # could belong to another roster account.
            equivalent = names[exact[0]].replace("i", "l")
            confusable = [
                slot for slot, name in names.items()
                if name.replace("i", "l") == equivalent
            ]
            return exact[0] if confusable == exact else None
        for candidate in candidates:
            near = [
                slot for slot, name in names.items()
                if len(name) >= _HOME_NAME_FUZZY_MIN_LETTERS
                and _within_one_edit(candidate, name)
            ]
            if len(near) == 1:
                near_matches.add(near[0])
            elif near:
                near_matches.add(None)

    if len(near_matches) == 1 and None not in near_matches:
        slot = next(iter(near_matches))
        logging.info(
            "[ACCOUNT SWITCH] OCR read the name of %s with one letter different.", slot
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
        try:
            self._capture_timeout_parameter = self._timeout_parameter(
                capture, ("timeout_seconds", "timeout")
            )
        except (TypeError, ValueError):
            self._capture_timeout_parameter = None
        try:
            self._verify_home_timeout_parameter = self._timeout_parameter(
                verify_home, ("timeout_seconds", "timeout")
            )
        except (TypeError, ValueError):
            self._verify_home_timeout_parameter = None
        self.capture_switch_list = capture_switch_list
        self.tap = tap
        self.swipe_up = swipe_up
        self.verify_home = verify_home
        self.cancel_check = cancel_check
        self.sleep = sleep
        self.account_names = {}

    @staticmethod
    def _timeout_parameter(callback, names):
        target = getattr(callback, "side_effect", None)
        if not callable(target):
            target = callback
        parameters = inspect.signature(target).parameters
        for name in names:
            if name in parameters:
                return name
        if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
            return names[0]
        return None

    def _verify_home_with_deadline(self, deadline=None):
        if deadline is None:
            return self.verify_home()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Account verification deadline expired before Home Village verification.")
        if self._verify_home_timeout_parameter:
            self.verify_home(**{self._verify_home_timeout_parameter: remaining})
        else:
            self.verify_home()
        if time.monotonic() >= deadline:
            raise TimeoutError("Home Village verification exceeded the account verification deadline.")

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

    def _wait(self, label, detect, *, timeout=12.0, deadline=None):
        deadline = deadline if deadline is not None else time.monotonic() + timeout
        previous = None
        while time.monotonic() < deadline:
            self._check_cancelled()
            if self.capture_switch_list and label.startswith("switch_") and label != "switch_arrows":
                frame = self.capture_switch_list()
            else:
                remaining = deadline - time.monotonic()
                if remaining < _MIN_CAPTURE_SECONDS:
                    # An ADB screencap takes about 1.5s on the emulator. Starting
                    # one with less time left can only time out.
                    break
                try:
                    if self._capture_timeout_parameter:
                        frame = self.capture(label, **{self._capture_timeout_parameter: remaining})
                    else:
                        frame = self.capture(label)
                except subprocess.TimeoutExpired as exc:
                    logging.warning(
                        "[ACCOUNT SWITCH] Screenshot for %s timed out; treating it as a missed frame: %s",
                        label, exc,
                    )
                    previous = None
                    wait = deadline - time.monotonic()
                    if wait > 0:
                        self.sleep(min(0.5, wait))
                    continue
            match = detect(frame)
            if time.monotonic() >= deadline:
                break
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

    def name_shape_path(self, account):
        return self.profiles / account / "name_shape.png"

    def _load_name_shapes(self):
        """Saved name shapes of roster accounts, learned for their current names."""
        shapes = {}
        for account, name in self.account_names.items():
            shape = load_name_shape(self.name_shape_path(account), name)
            if shape is not None:
                shapes[account] = shape
        return shapes

    def _learn_name_shape(self, account, evidence, saved_shapes):
        """Save the name shape after OCR verified ``account`` on two frames.

        A shape is learned once per village name. It is not saved when this
        account already has a shape (the shape check rejected these frames),
        when the two frames' shapes disagree, or when the frame looks like
        another account's saved shape.
        """
        name = self.account_names.get(account)
        if not name or len(evidence) < 2:
            return
        previous, latest = evidence[-2:]
        if any(
            (item["account"], item["method"]) != (account, "ocr")
            for item in (previous, latest)
        ):
            return
        if account in saved_shapes:
            logging.info(
                "[ACCOUNT SWITCH] Kept the saved name shape of %s although it did "
                "not match this screen. Delete %s to learn it again.",
                account, self.name_shape_path(account),
            )
            return
        if not shapes_agree(previous["shape"], latest["shape"]):
            logging.info(
                "[ACCOUNT SWITCH] Not saving the name shape of %s: "
                "the two frames' shapes differ.", account,
            )
            return
        shape_match = latest["shape_match"]
        if (
            shape_match is not None
            and shape_match.best_account not in (None, account)
            and shape_match.best_score >= SHAPE_MIN_SCORE
        ):
            # The shape looked like another account; do not teach it this one.
            logging.warning(
                "[ACCOUNT SWITCH] Not saving the name shape of %s: "
                "it resembles %s (score=%.3f).",
                account, shape_match.best_account, shape_match.best_score,
            )
            return
        path = self.name_shape_path(account)
        try:
            save_name_shape(path, latest["shape"], name)
        except (OSError, ValueError):
            logging.exception(
                "[ACCOUNT SWITCH] Could not save the name shape of %s.", account
            )
            return
        logging.info(
            "[ACCOUNT SWITCH] Saved the name shape of %s to %s.", account, path
        )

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

        # Home Village gets its own budget; the name check starts a fresh one
        # once Home Village is confirmed.
        verification_deadline = time.monotonic() + _HOME_VERIFY_SECONDS

        def verify_home_for_account_identity():
            try:
                self._verify_home_with_deadline(verification_deadline)
            except AccountVerificationRequired:
                raise
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                logging.warning("[ACCOUNT SWITCH] Home Village verification timed out: %s", exc)
                raise AccountVerificationRequired(
                    f"Home Village verification timed out during account verification: {exc}"
                ) from exc
            except RuntimeError as exc:
                raise AccountVerificationRequired(
                    "Home Village could not be verified during account identity verification."
                ) from exc

        verify_home_for_account_identity()
        verification_deadline = time.monotonic() + _NAME_VERIFY_SECONDS
        popup_tapped = False
        home_needs_verification = False
        latest_frame = None
        name_shapes = self._load_name_shapes()
        evidence = []

        def capture_verification_frame(label):
            remaining = verification_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Account name verification deadline expired before screenshot capture.")
            if self._capture_timeout_parameter:
                frame = self.capture(label, **{self._capture_timeout_parameter: remaining})
            else:
                frame = self.capture(label)
            if time.monotonic() >= verification_deadline:
                raise TimeoutError("Screenshot capture exceeded the account name verification deadline.")
            return frame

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
                        capture_screenshot_frame=capture_verification_frame,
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
                shape = extract_name_shape(crop)
                shape_match = (
                    match_name_shape(shape, name_shapes)
                    if shape is not None and name_shapes else None
                )
                reads = {}
                if shape_match is not None and shape_match.account is not None:
                    matched, method = shape_match.account, "shape"
                else:
                    matched = _read_home_village_account(
                        crop,
                        self.account_names,
                        deadline=verification_deadline,
                        monotonic=time.monotonic,
                        report=reads,
                    )
                    method = "ocr"
                evidence.append({
                    "account": matched, "method": method, "shape": shape,
                    "shape_match": shape_match, "reads": reads,
                })
                if matched in missing:
                    matches.append(matched)
            return matches[0] if len(matches) == 1 else None

        def identify_account_name(frame):
            return identify(frame)

        try:
            account = self._wait(
                "account_home_name",
                identify_account_name,
                deadline=verification_deadline,
            )
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            account = None
            timeout_reason = f"Account name verification timed out during capture or OCR: {exc}"
        else:
            timeout_reason = (
                "Account name verification exceeded its 15-second name check deadline."
                if time.monotonic() >= verification_deadline
                else ""
            )
        if account is None:
            if isinstance(latest_frame, np.ndarray):
                path = self.screenshots / "debug" / f"account_name_unverified_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
                try:
                    save_screenshot_diagnostic(latest_frame, path)
                    logging.warning("[ACCOUNT SWITCH] Saved the unverified Home Village frame to %s", path)
                except (OSError, RuntimeError, ValueError):
                    logging.exception("[ACCOUNT SWITCH] Could not save the unverified Home Village frame.")
            self._log_name_evidence(evidence)
            if timeout_reason:
                logging.warning("[ACCOUNT SWITCH] Account name verification timed out: %s", timeout_reason)
                raise AccountVerificationRequired(timeout_reason)
            logging.warning("[ACCOUNT SWITCH] Account name did not uniquely match the expected roster.")
            raise AccountVerificationRequired("Could not verify a unique account name on Home Village.")
        latest = evidence[-1] if evidence else None
        by_shape = latest is not None and (latest["account"], latest["method"]) == (
            account, "shape"
        )
        if by_shape:
            shape_match = latest["shape_match"]
            logging.info(
                "[ACCOUNT SWITCH] Verified %s by its saved name shape "
                "(score=%.3f next=%.3f mismatched_pixels=%s).",
                account, shape_match.best_score, shape_match.next_score,
                shape_match.best_mismatch,
            )
        else:
            logging.info(
                "[ACCOUNT SWITCH] Verified %s by its Home Village name.", account
            )
            self._learn_name_shape(account, evidence, name_shapes)
        return account

    @staticmethod
    def _log_name_evidence(evidence):
        if not evidence:
            return
        latest = evidence[-1]
        shape_match = latest["shape_match"]
        if latest["shape"] is None:
            shape_text = "no name letters found"
        elif shape_match is None:
            shape_text = "no saved shapes"
        else:
            shape_text = (
                f"best={shape_match.best_account} score={shape_match.best_score:.3f} "
                f"next={shape_match.next_score:.3f} "
                f"mismatched_pixels={shape_match.best_mismatch}"
            )
        reads = "; ".join(
            f"{label}={texts!r}" for label, texts in latest["reads"].items()
        ) or "none"
        logging.warning(
            "[ACCOUNT SWITCH] Name check on the last frame: OCR reads: %s. "
            "Name shape: %s.",
            reads, shape_text,
        )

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

        point = self._wait("switch_account_row", target_row, timeout=6.0)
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
        observed = self.verify_account(identity_accounts)
        if observed != target:
            logging.warning(
                "[ACCOUNT SWITCH] Identity mismatch after selection: expected=%s observed=%s.",
                target,
                observed,
            )
            raise AccountVerificationRequired(f"The loaded account could not be verified as {target}.")
