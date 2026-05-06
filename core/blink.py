"""
core/blink.py — Blink Detection & OS Click Execution Module
============================================================
Implements a robust EAR-driven state machine that classifies per-frame eye
aspect ratio values into validated blink events, then groups those blinks
into click gestures and dispatches OS mouse clicks via PyAutoGUI.

Gesture rules (from the OptiCursor PRD)
-----------------------------------------
* **Double-blink** — 2 valid blinks within ``double_window_ms``  → left-click
* **Triple-blink** — 3 valid blinks within ``triple_window_ms``  → right-click
* **Natural blink** — isolated blink of 50–300 ms              → SINGLE (no click)
* Blinks shorter than ``min_blink_ms`` (noise/micro-squint)    → discarded
* Blinks longer than ``max_blink_ms`` (intentional wink/close) → discarded
* Once a double or triple gesture fires, the blink buffer is cleared immediately
  to prevent the same sequence from triggering again.

Anti-false-positive design
--------------------------
Natural involuntary blinks (~150 ms, isolated) produce :attr:`BlinkEvent.SINGLE`
and are intentionally *not* connected to any click action.  Only deliberate,
rapid multi-blink sequences within the configured windows produce DOUBLE/TRIPLE.

Dependencies (external):
    - pyautogui  (OS click dispatch — imported lazily inside ClickExecutor)
    - time       (monotonic clock)
    - enum, dataclasses, collections (stdlib)

Dependencies (internal):
    None — this module is self-contained and does not import other OptiCursor
    modules, so it can be tested in isolation.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Deque, Optional

# ---------------------------------------------------------------------------
# Module-level logger (stdlib — keeps this module self-contained)
# ---------------------------------------------------------------------------
log = logging.getLogger(__name__)
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    log.addHandler(_h)
    log.setLevel(logging.DEBUG)


# ---------------------------------------------------------------------------
# BlinkEvent — public gesture classification result
# ---------------------------------------------------------------------------

class BlinkEvent(Enum):
    """
    Classification of the blink gesture detected in the current frame.

    Returned by :meth:`BlinkDetector.update` once per frame.

    Attributes:
        NONE:   No state change worth reporting this frame.
        SINGLE: A single validated blink completed (natural blink — no click).
        DOUBLE: A double-blink gesture completed → left-click.
        TRIPLE: A triple-blink gesture completed → right-click.
    """
    NONE   = auto()
    SINGLE = auto()
    DOUBLE = auto()
    TRIPLE = auto()


# ---------------------------------------------------------------------------
# Blink — single validated blink record
# ---------------------------------------------------------------------------

@dataclass
class Blink:
    """
    Immutable record of one validated blink cycle.

    Timestamps use :func:`time.monotonic` so they are safe across system-clock
    adjustments and measure only elapsed time (no wall-clock drift).

    Attributes:
        start_time: :func:`time.monotonic` timestamp when the eye began closing.
        end_time:   :func:`time.monotonic` timestamp when the eye fully reopened.
    """
    start_time: float  # time.monotonic()
    end_time:   float  # time.monotonic()

    @property
    def duration_ms(self) -> float:
        """Duration of the blink in milliseconds (always ≥ 0)."""
        return max(0.0, (self.end_time - self.start_time) * 1_000.0)

    def __repr__(self) -> str:
        return (
            f"Blink(duration={self.duration_ms:.1f}ms, "
            f"start={self.start_time:.4f}, end={self.end_time:.4f})"
        )


# ---------------------------------------------------------------------------
# Internal state-machine states
# ---------------------------------------------------------------------------

class _EyeState(Enum):
    """States of the per-frame EAR state machine inside :class:`BlinkDetector`."""
    OPEN    = auto()   # EAR is above threshold — eye is open
    CLOSING = auto()   # EAR just dropped below threshold (first frame below)
    CLOSED  = auto()   # EAR has been below threshold for ≥ 1 additional frame
    OPENING = auto()   # EAR just rose back above threshold — blink ending


# ---------------------------------------------------------------------------
# BlinkDetector
# ---------------------------------------------------------------------------

class BlinkDetector:
    """
    Per-frame EAR analyser that classifies blink patterns into gesture events.

    Call :meth:`update` exactly once per frame with the *averaged* EAR of
    both eyes.  The method returns a :class:`BlinkEvent` indicating what (if
    anything) was just detected.

    State machine
    ~~~~~~~~~~~~~
    ::

        OPEN ──(EAR < threshold)──► CLOSING
               ◄──(EAR ≥ threshold, 1 frame)── CLOSING   (false alarm)
        CLOSING ──(EAR < threshold again)──► CLOSED
        CLOSED ──(EAR ≥ threshold)──► OPENING
        OPENING ──(always)──► OPEN  +  record Blink + evaluate gesture

    The ``CLOSING → CLOSED`` requirement means a single frame of noise below
    the threshold never counts as a blink — the eye must stay closed for at
    least two consecutive frames before the closure is tracked.

    Buffer pruning
    ~~~~~~~~~~~~~~
    On every call to :meth:`update`, blinks older than ``triple_window_ms``
    are evicted from the deque so memory usage is bounded regardless of how
    long the application runs.

    Args:
        ear_threshold:    EAR value below which the eye is considered closed.
        double_window_ms: Maximum gap (ms) between blink[0] and blink[1] for a
                          double-blink gesture.
        triple_window_ms: Maximum gap (ms) between blink[0] and blink[2] for a
                          triple-blink gesture.
        min_blink_ms:     Minimum valid blink duration; shorter blinks are noise.
        max_blink_ms:     Maximum valid blink duration; longer events are winks,
                          not click gestures.
    """

    def __init__(
        self,
        ear_threshold:    float = 0.21,
        double_window_ms: float = 600.0,
        triple_window_ms: float = 1_000.0,
        min_blink_ms:     float = 50.0,
        max_blink_ms:     float = 300.0,
    ) -> None:
        self._threshold       = ear_threshold
        self._double_win      = double_window_ms / 1_000.0   # convert to seconds
        self._triple_win      = triple_window_ms / 1_000.0
        self._min_dur         = min_blink_ms     / 1_000.0
        self._max_dur         = max_blink_ms     / 1_000.0

        self._baseline_ear    = 0.35  # Default expected open EAR
        self._baseline_alpha  = 0.05  # EMA coefficient for baseline tracking

        # Internal state machine.
        self._state: _EyeState          = _EyeState.OPEN
        self._close_start: Optional[float] = None   # monotonic timestamp

        # Rolling buffer of validated Blink objects, oldest first.
        self._buffer: Deque[Blink] = deque()
        self._last_gesture_time: float = 0.0

        log.info(
            "BlinkDetector initialised "
            "(thr=%.3f, dbl=%.0fms, tri=%.0fms, "
            "min=%.0fms, max=%.0fms).",
            ear_threshold, double_window_ms, triple_window_ms,
            min_blink_ms, max_blink_ms,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, ear: float) -> BlinkEvent:
        """
        Advance the state machine with the averaged EAR for the current frame.

        This is the primary hot-path method.  It must be called **once per
        frame** with the mean of left and right EAR values.

        Args:
            ear: Averaged Eye Aspect Ratio for the current frame.
                 Typically in the range ``[0.0, 0.4]``.

        Returns:
            :class:`BlinkEvent` indicating the gesture (if any) that was just
            completed.  Returns :attr:`BlinkEvent.NONE` on most frames.
        """
        now = time.monotonic()
        event = BlinkEvent.NONE
        
        # ── Adaptive Baseline ─────────────────────────────────────────
        if self._state is _EyeState.OPEN:
            # Only update baseline if the eye is reasonably open, avoiding polluting
            # the baseline with squinting frames.
            if ear > self._baseline_ear * 0.8:
                self._baseline_ear = (1 - self._baseline_alpha) * self._baseline_ear + self._baseline_alpha * ear
        
        # The user's threshold setting assumes a classic open EAR of ~0.30.
        # By scaling the baseline, the threshold becomes adaptive to the user's actual open EAR.
        dynamic_threshold = self._baseline_ear * (self._threshold / 0.30)

        # ── State transitions ─────────────────────────────────────────
        if self._state is _EyeState.OPEN:
            if ear < dynamic_threshold:
                self._state       = _EyeState.CLOSING
                self._close_start = now
                log.debug("Eye CLOSING (EAR=%.3f, Baseline=%.3f, Thr=%.3f).", ear, self._baseline_ear, dynamic_threshold)

        elif self._state is _EyeState.CLOSING:
            if ear < dynamic_threshold:
                # Still below threshold → confirm closure.
                self._state = _EyeState.CLOSED
                log.debug("Eye CLOSED confirmed.")
            else:
                # EAR recovered in one frame — transient noise, discard.
                log.debug(
                    "False-alarm blink discarded (EAR %.3f recovered after 1 frame).", ear
                )
                self._state       = _EyeState.OPEN
                self._close_start = None

        elif self._state is _EyeState.CLOSED:
            if ear >= dynamic_threshold:
                self._state = _EyeState.OPENING
                log.debug("Eye OPENING (EAR=%.3f).", ear)

        elif self._state is _EyeState.OPENING:
            # ── Blink cycle complete ──────────────────────────────────
            event = self._finalise_blink(now)
            # Always return to OPEN regardless of whether the blink was valid.
            self._state       = _EyeState.OPEN
            self._close_start = None

        # If we are OPEN and have 2 blinks, check if the triple window just expired.
        if self._state is _EyeState.OPEN and event == BlinkEvent.NONE and len(self._buffer) == 2:
            span_from_first = now - self._buffer[0].start_time
            if span_from_first > self._triple_win:
                span_two = self._buffer[-1].end_time - self._buffer[0].start_time
                if span_two <= self._double_win:
                    log.info(
                        "DOUBLE-blink gesture matured (span=%.0f ms) → left-click.",
                        span_two * 1_000.0,
                    )
                    self._last_gesture_time = now
                    self._buffer.clear()
                    event = BlinkEvent.DOUBLE

        # ── Prune stale blinks every frame (bounded memory) ──────────
        self._prune(now)

        return event

    def reset(self) -> None:
        """
        Clear all internal state and the blink buffer.

        Call this when tracking is lost (face leaves the frame) or when the
        user requests a reset from the UI, to prevent stale partial gestures
        from contaminating the next tracking session.
        """
        self._state       = _EyeState.OPEN
        self._close_start = None
        self._buffer.clear()
        self._last_gesture_time = 0.0
        log.info("BlinkDetector reset.")

    def get_blink_buffer(self) -> list[Blink]:
        """
        Return a snapshot of the current pending blink list (oldest first).

        The list contains only blinks that are still within the triple-blink
        time window and have not yet been consumed by a gesture.

        Returns:
            A fresh ``list[Blink]`` — modifying it does not affect the detector.
        """
        return list(self._buffer)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _finalise_blink(self, end_time: float) -> BlinkEvent:
        """
        Validate the completed blink and classify any pending gesture.

        Called exactly once each time the state machine reaches
        :attr:`_EyeState.OPENING`.

        Args:
            end_time: :func:`time.monotonic` timestamp of the eye re-opening.

        Returns:
            The :class:`BlinkEvent` that should be reported to the caller.
        """
        if self._close_start is None:
            # Should not happen in normal flow, but guard defensively.
            log.warning("_finalise_blink called with no close_start — discarding.")
            return BlinkEvent.NONE

        blink = Blink(start_time=self._close_start, end_time=end_time)
        dur   = blink.duration_ms

        if end_time - self._last_gesture_time < 0.8:
            log.debug("Blink rejected: Too soon after last gesture (< 800ms).")
            return BlinkEvent.NONE

        # ── Duration gate ────────────────────────────────────────────
        if dur < self._min_dur * 1_000.0:
            log.debug(
                "Blink rejected: too short (%.1f ms < %.0f ms).",
                dur, self._min_dur * 1_000.0,
            )
            return BlinkEvent.NONE

        if dur > self._max_dur * 1_000.0:
            log.debug(
                "Blink rejected: too long (%.1f ms > %.0f ms).",
                dur, self._max_dur * 1_000.0,
            )
            return BlinkEvent.NONE

        # ── Valid blink — add to buffer ───────────────────────────────
        self._buffer.append(blink)
        log.info(
            "Blink validated (%.1f ms). Buffer size: %d.",
            dur, len(self._buffer),
        )

        # ── Gesture classification (checked in priority order) ────────
        return self._classify()

    def _classify(self) -> BlinkEvent:
        """
        Examine the blink buffer and return the highest-priority gesture that
        has been completed, clearing the buffer if a gesture fires.

        Triple is checked before double so that a 3-blink sequence is not
        accidentally consumed as a double midway through.

        Returns:
            :class:`BlinkEvent.TRIPLE`, :class:`BlinkEvent.DOUBLE`,
            :class:`BlinkEvent.SINGLE`, or :class:`BlinkEvent.NONE`.
        """
        n = len(self._buffer)

        # ── Triple-blink check ────────────────────────────────────────
        if n >= 3:
            span = self._buffer[-1].end_time - self._buffer[-3].start_time
            if span <= self._triple_win:
                log.info(
                    "TRIPLE-blink gesture detected (span=%.0f ms) → right-click.",
                    span * 1_000.0,
                )
                self._last_gesture_time = time.monotonic()
                self._buffer.clear()
                return BlinkEvent.TRIPLE

        # ── Double-blink check ────────────────────────────────────────
        # Only fire double after the triple window has expired to avoid
        # cutting off a triple that is still in progress.
        # Strategy: fire double only when we have exactly 2 blinks OR the
        # gap from blink[-2] to now already exceeds the triple window.
        if n >= 2:
            span_two  = self._buffer[-1].end_time - self._buffer[-2].start_time
            # How long since the second (most recent) blink ended?
            age_since_last = time.monotonic() - self._buffer[-1].end_time

            if span_two <= self._double_win:
                # Fire immediately only if a third blink cannot plausibly
                # arrive within the triple window from the first blink.
                # "Plausible" = the first blink is already older than
                # (triple_window - one typical inter-blink gap).
                span_from_first = time.monotonic() - self._buffer[-2].start_time
                if span_from_first > self._triple_win:
                    log.info(
                        "DOUBLE-blink gesture detected (span=%.0f ms) → left-click.",
                        span_two * 1_000.0,
                    )
                    self._last_gesture_time = time.monotonic()
                    self._buffer.clear()
                    return BlinkEvent.DOUBLE

        # ── Single (valid blink, no pattern yet) ─────────────────────
        if n == 1:
            log.debug("SINGLE blink recorded — waiting for pattern or expiry.")
            return BlinkEvent.SINGLE

        return BlinkEvent.NONE

    def _prune(self, now: float) -> None:
        """
        Evict blinks from the left of the deque that are older than
        ``triple_window_ms`` so the buffer cannot grow unboundedly.

        Args:
            now: Current :func:`time.monotonic` timestamp.
        """
        cutoff = now - self._triple_win
        pruned = 0
        while self._buffer and self._buffer[0].end_time < cutoff:
            self._buffer.popleft()
            pruned += 1
        if pruned:
            log.debug("Pruned %d stale blink(s) from buffer.", pruned)


# ---------------------------------------------------------------------------
# ClickExecutor
# ---------------------------------------------------------------------------

class ClickExecutor:
    """
    Translates :class:`BlinkEvent` gestures into OS mouse click actions.

    Click dispatch is intentionally separated from :class:`BlinkDetector` so
    that the detector can be unit-tested without triggering real mouse events,
    and so that the executor can be swapped out for a mock in tests.

    The executor is stateless between clicks.  PyAutoGUI is imported at
    construction time but no OS interaction happens in ``__init__``.

    Args:
        failsafe: Initial value for :attr:`failsafe_enabled`.  When ``True``,
                  moving the mouse to the top-left corner of the screen
                  raises a ``pyautogui.FailSafeException`` to emergency-stop
                  the application.
    """

    def __init__(self, failsafe: bool = False) -> None:
        import pyautogui as _pag
        self._pag = _pag
        self.failsafe_enabled = failsafe   # calls the setter
        log.info(
            "ClickExecutor initialised (failsafe=%s).", failsafe
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def failsafe_enabled(self) -> bool:
        """
        When ``True``, moving the mouse to screen corner raises an exception,
        providing an emergency stop mechanism.
        """
        return self._pag.FAILSAFE

    @failsafe_enabled.setter
    def failsafe_enabled(self, value: bool) -> None:
        self._pag.FAILSAFE = value
        log.debug("PyAutoGUI FAILSAFE set to %s.", value)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, event: BlinkEvent) -> None:
        """
        Dispatch an OS mouse click based on the given blink gesture.

        * :attr:`BlinkEvent.DOUBLE` → :func:`pyautogui.click` (left-click)
        * :attr:`BlinkEvent.TRIPLE` → :func:`pyautogui.rightClick` (right-click)
        * :attr:`BlinkEvent.SINGLE` / :attr:`BlinkEvent.NONE` → no action

        The click fires at the **current cursor position** — cursor placement
        is managed by :class:`~core.gaze.GazeMapper` upstream.

        Args:
            event: The :class:`BlinkEvent` returned by :meth:`BlinkDetector.update`.
        """
        ts = time.monotonic()

        if event is BlinkEvent.DOUBLE:
            log.info("[t=%.3f] ClickExecutor: LEFT-CLICK (double-blink).", ts)
            self._pag.click()

        elif event is BlinkEvent.TRIPLE:
            log.info("[t=%.3f] ClickExecutor: RIGHT-CLICK (triple-blink).", ts)
            self._pag.rightClick()

        elif event is BlinkEvent.SINGLE:
            log.debug("[t=%.3f] ClickExecutor: SINGLE blink — no action.", ts)

        # BlinkEvent.NONE — silent no-op


# ---------------------------------------------------------------------------
# Simulation / self-test
# ---------------------------------------------------------------------------

def _make_ear_sequence(
    open_val: float,
    closed_val: float,
    open_frames: int,
    closed_frames: int,
) -> list[float]:
    """Return a list of EAR values for one blink (open→closed→open)."""
    return (
        [open_val] * open_frames
        + [closed_val] * closed_frames
        + [open_val] * open_frames
    )


def simulate_blink_sequence() -> None:
    """
    Drive a :class:`BlinkDetector` with synthetic EAR sequences and verify
    the expected :class:`BlinkEvent` output.

    Sequence
    --------
    1. **Natural blink** — 8 closed frames (~133 ms at 60 fps) isolated by
       a long open period → expect :attr:`BlinkEvent.SINGLE` (no click).
    2. **Double-blink** — two blinks separated by ~200 ms → expect
       :attr:`BlinkEvent.DOUBLE`.
    3. **Triple-blink** — three blinks inside 800 ms → expect
       :attr:`BlinkEvent.TRIPLE`.

    Assertions are printed with ✓ / ✗ to avoid requiring pytest.
    """
    # Simulate at 60 fps: 1 frame ≈ 16.67 ms
    FPS         = 60.0
    FRAME_MS    = 1_000.0 / FPS
    OPEN        = 0.30   # typical open-eye EAR
    CLOSED      = 0.10   # typical closed-eye EAR

    # Detector tuned to the simulated frame rate.
    # min_blink_ms = 3 frames  ≈ 50 ms
    # max_blink_ms = 18 frames ≈ 300 ms
    detector = BlinkDetector(
        ear_threshold    = 0.21,
        double_window_ms = 600.0,
        triple_window_ms = 1_000.0,
        min_blink_ms     = 50.0,
        max_blink_ms     = 300.0,
    )

    # ── Build EAR timeline ────────────────────────────────────────────
    # Natural blink: 8 closed frames (~133 ms) preceded and followed by 30 open
    # frames (~500 ms).
    OPEN_LONG  = 30   # ~500 ms gap between sequences
    OPEN_SHORT = 6    # ~100 ms inter-blink gap inside a double/triple
    NATURAL_CLOSED = 8   # 8 × 16.67 ms ≈ 133 ms  (valid, 50–300 ms)
    BLINK_CLOSED   = 5   # 5 × 16.67 ms ≈ 83 ms   (valid, 50–300 ms)

    timeline: list[float] = []

    # --- Natural blink --------------------------------------------------
    timeline += [OPEN] * OPEN_LONG
    timeline += _make_ear_sequence(OPEN, CLOSED, OPEN_SHORT, NATURAL_CLOSED)
    timeline += [OPEN] * OPEN_LONG   # long pause so no double forms

    # --- Double-blink ---------------------------------------------------
    timeline += [OPEN] * OPEN_LONG
    timeline += _make_ear_sequence(OPEN, CLOSED, OPEN_SHORT, BLINK_CLOSED)
    # Inter-blink gap: OPEN_SHORT frames
    timeline += _make_ear_sequence(OPEN, CLOSED, OPEN_SHORT, BLINK_CLOSED)
    timeline += [OPEN] * OPEN_LONG

    # --- Triple-blink ---------------------------------------------------
    timeline += [OPEN] * OPEN_LONG
    timeline += _make_ear_sequence(OPEN, CLOSED, OPEN_SHORT, BLINK_CLOSED)
    timeline += _make_ear_sequence(OPEN, CLOSED, OPEN_SHORT, BLINK_CLOSED)
    timeline += _make_ear_sequence(OPEN, CLOSED, OPEN_SHORT, BLINK_CLOSED)
    timeline += [OPEN] * OPEN_LONG

    # ── Replay timeline ───────────────────────────────────────────────
    print("=" * 72)
    print("BlinkDetector simulation  (60 fps synthetic EAR stream)")
    print(f"{'Frame':>6}  {'EAR':>6}  {'State':>10}  Event")
    print("-" * 72)

    # We need time.monotonic to advance realistically.
    # Monkey-patch monotonic to return a controlled clock.
    import unittest.mock as _mock

    simulated_time: float = 0.0
    original_monotonic = time.monotonic

    collected_events: list[BlinkEvent] = []

    with _mock.patch("time.monotonic", side_effect=lambda: simulated_time):
        for i, ear in enumerate(timeline):
            simulated_time = i * (FRAME_MS / 1_000.0)
            event = detector.update(ear)
            collected_events.append(event)
            if event is not BlinkEvent.NONE:
                print(
                    f"{i:>6}  {ear:>6.3f}  {detector._state.name:>10}  "
                    f">>> {event.name}"
                )
            elif i % 10 == 0:
                print(
                    f"{i:>6}  {ear:>6.3f}  {detector._state.name:>10}  {event.name}"
                )

    # ── Assertions ────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("Assertion results:")

    def _assert(label: str, condition: bool) -> None:
        mark = "✓" if condition else "✗  FAIL"
        print(f"  {mark}  {label}")
        if not condition:
            raise AssertionError(label)

    singles = [e for e in collected_events if e is BlinkEvent.SINGLE]
    doubles = [e for e in collected_events if e is BlinkEvent.DOUBLE]
    triples = [e for e in collected_events if e is BlinkEvent.TRIPLE]

    _assert("At least one SINGLE event fired (natural blink recognised)", len(singles) >= 1)
    _assert("Exactly one DOUBLE event fired",  len(doubles) == 1)
    _assert("Exactly one TRIPLE event fired",  len(triples) == 1)
    _assert("No spurious DOUBLE events",        len(doubles) <= 1)
    _assert("No spurious TRIPLE events",        len(triples) <= 1)

    print("\nAll assertions passed. Simulation complete.")
    print("=" * 72)


if __name__ == "__main__":
    simulate_blink_sequence()
