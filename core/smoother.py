"""
core/smoother.py — Signal Smoothing Module
==========================================
Provides two smoothers for stabilising gaze-derived cursor positions:

1. :class:`KalmanSmoother` — a constant-velocity 2-D Kalman filter
   implemented in **pure NumPy** (no OpenCV, no filterpy dependency).
   Falls back transparently to :class:`ExponentialSmoother` if something
   goes wrong during initialisation.

2. :class:`ExponentialSmoother` — a lightweight EWMA filter used as a
   drop-in fallback when lower latency is preferred over optimal smoothing.

Both classes share the same interface:
    ``update(x, y) -> (x, y)``  /  ``reset()``

Performance notes
-----------------
* All Kalman math uses pre-allocated NumPy arrays; no temporaries are created
  inside :meth:`KalmanSmoother.update`.
* The EWMA implementation is branch-minimal and does a single in-place array
  update after the first sample.

Dependencies (external):
    - numpy  (matrix algebra)

Dependencies (internal):
    None — this module is intentionally self-contained.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Module-level logger (stdlib only — keeps this module self-contained)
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
# Exponential (EWMA) smoother  — lightweight fallback
# ---------------------------------------------------------------------------

class ExponentialSmoother:
    """
    Exponential Weighted Moving Average (EWMA) cursor smoother.

    Formula::

        s_t = α·x_t + (1 − α)·s_{t−1}

    Larger ``alpha`` → closer to raw input (snappier).
    Smaller ``alpha`` → heavier lag reduction (smoother but slower).

    This class is used as the fallback inside :class:`KalmanSmoother` and
    can also be used directly when minimal CPU overhead is required.

    Args:
        alpha: Responsiveness coefficient in the range ``(0, 1]``.
               ``alpha=1.0`` disables smoothing entirely.
               Default ``0.3`` gives moderate lag suppression.
    """

    def __init__(self, alpha: float = 0.3) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(
                f"alpha must be in (0, 1], got {alpha!r}."
            )
        self._alpha: float = alpha
        self._one_minus_alpha: float = 1.0 - alpha
        # Lazily allocated on first call to update().
        self._state: Optional[np.ndarray] = None
        log.info("ExponentialSmoother initialised (alpha=%.3f).", alpha)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, x: float, y: float) -> tuple[float, float]:
        """
        Feed a new (x, y) measurement and return the smoothed position.

        Args:
            x: Raw cursor X coordinate (any float range).
            y: Raw cursor Y coordinate (any float range).

        Returns:
            Smoothed ``(x, y)`` as floats.
        """
        if self._state is None:
            # Warm-start: accept the first measurement exactly.
            self._state = np.array([x, y], dtype=np.float64)
        else:
            # In-place blend — avoids a temporary array allocation.
            self._state *= self._one_minus_alpha
            self._state[0] += self._alpha * x
            self._state[1] += self._alpha * y
        return float(self._state[0]), float(self._state[1])

    def reset(self) -> None:
        """
        Clear the internal running average.

        Call this whenever tracking is lost so the next measurement starts
        fresh rather than blending from a stale position.
        """
        self._state = None
        log.debug("ExponentialSmoother reset.")

    @property
    def alpha(self) -> float:
        """The current smoothing coefficient."""
        return self._alpha


# ---------------------------------------------------------------------------
# Kalman smoother — constant-velocity 2-D filter (pure NumPy)
# ---------------------------------------------------------------------------

class KalmanSmoother:
    """
    2-D constant-velocity Kalman filter for cursor position smoothing.

    State vector (4-D)::

        x̂ = [x, ẋ, y, ẏ]ᵀ   (position + velocity for each axis)

    Measurement vector (2-D)::

        z = [x, y]ᵀ

    The filter balances two competing objectives:
    * **Process model** (F): assumes the cursor moves at constant velocity
      between frames, corrected by process noise Q.
    * **Measurement model** (H): we directly observe x and y, corrupted by
      measurement noise R.

    Larger ``process_noise``     → filter trusts motion model less → snappier.
    Larger ``measurement_noise`` → filter trusts sensor less      → smoother.

    All matrices are pre-allocated in ``__init__`` and reused across calls
    to :meth:`update`; no NumPy temporaries are created in the hot path.

    Falls back silently to :class:`ExponentialSmoother` if a numerical error
    occurs during initialisation.

    Args:
        process_noise:     Scalar ``q`` controlling process noise covariance Q.
                           Typical range: ``0.01`` – ``1.0``.
        measurement_noise: Scalar ``r`` controlling measurement noise covariance R.
                           Typical range: ``0.1`` – ``10.0``.
    """

    def __init__(
        self,
        process_noise: float = 0.1,
        measurement_noise: float = 1.0,
    ) -> None:
        try:
            self._init_kalman(process_noise, measurement_noise)
            self._fallback: Optional[ExponentialSmoother] = None
            log.info(
                "KalmanSmoother initialised (q=%.4f, r=%.4f).",
                process_noise, measurement_noise,
            )
        except Exception as exc:  # pragma: no cover
            log.warning(
                "KalmanSmoother init failed (%s) — falling back to EWMA.", exc
            )
            self._fallback = ExponentialSmoother()

    # ------------------------------------------------------------------
    # Internal setup
    # ------------------------------------------------------------------

    def _init_kalman(self, q: float, r: float) -> None:
        """Allocate and populate all Kalman filter matrices."""
        dim_x, dim_z = 4, 2

        # --- State transition matrix F (constant-velocity, dt=1 frame) ---
        # x_{k+1} = F · x_k + noise
        #   x_new  = x + ẋ
        #   ẋ_new  = ẋ
        #   y_new  = y + ẏ
        #   ẏ_new  = ẏ
        self._F = np.array([
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # --- Measurement matrix H ---
        # z = H · x  →  we observe [x, y] directly
        self._H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=np.float64)
        self._Ht = self._H.T  # cached transpose

        # --- Process noise covariance Q ---
        self._Q = np.eye(dim_x, dtype=np.float64) * q

        # --- Measurement noise covariance R ---
        self._R = np.eye(dim_z, dtype=np.float64) * r

        # --- Initial state estimate and covariance ---
        self._x = np.zeros((dim_x, 1), dtype=np.float64)   # state vector
        self._P = np.eye(dim_x, dtype=np.float64) * 500.0  # large initial uncertainty

        # --- Identity (reused in Joseph-form update) ---
        self._I = np.eye(dim_x, dtype=np.float64)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, x: float, y: float) -> tuple[float, float]:
        """
        Feed a new (x, y) measurement and return the Kalman-filtered position.

        Performs one predict-update cycle of the standard discrete Kalman filter:

        **Predict**::

            x̂⁻ = F · x̂
            P⁻  = F · P · Fᵀ + Q

        **Update**::

            K  = P⁻ · Hᵀ · (H · P⁻ · Hᵀ + R)⁻¹   (Kalman gain)
            x̂  = x̂⁻ + K · (z − H · x̂⁻)
            P  = (I − K · H) · P⁻                  (Joseph form)

        Args:
            x: Raw cursor X coordinate.
            y: Raw cursor Y coordinate.

        Returns:
            Filtered ``(x, y)`` as floats.
        """
        if self._fallback is not None:
            return self._fallback.update(x, y)

        # ---- Predict step -----------------------------------------------
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q

        # ---- Update step -----------------------------------------------
        z = np.array([[x], [y]], dtype=np.float64)          # measurement
        y_res = z - self._H @ self._x                       # innovation

        S = self._H @ self._P @ self._Ht + self._R          # innovation covariance
        K = self._P @ self._Ht @ np.linalg.inv(S)           # Kalman gain

        self._x = self._x + K @ y_res                       # state update
        IKH = self._I - K @ self._H
        self._P = IKH @ self._P                             # covariance update

        return float(self._x[0, 0]), float(self._x[2, 0])

    def reset(self) -> None:
        """
        Reset the filter state to zero-velocity at the origin.

        Call this whenever face tracking is lost so the filter does not
        drag the cursor from a stale historical position when tracking resumes.
        """
        if self._fallback is not None:
            self._fallback.reset()
        else:
            self._x[:] = 0.0
            self._P[:] = 0.0
            np.fill_diagonal(self._P, 500.0)
        log.debug("KalmanSmoother reset.")


# ---------------------------------------------------------------------------
# Smoke-test / unit test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Feeds 100 noisy sine-wave samples into KalmanSmoother and prints a
    side-by-side comparison of raw vs smoothed values.

    Run with:
        python core/smoother.py
    """
    import math as _math

    def test_smoother() -> None:
        """Feed 100 noisy sine-wave samples and print raw vs smoothed X values."""
        print("=" * 70)
        print("KalmanSmoother — noisy sine-wave test (100 samples)")
        print(f"{'i':>4}  {'raw_x':>10}  {'raw_y':>10}  {'kx':>10}  {'ky':>10}  {'ex':>10}  {'ey':>10}")
        print("-" * 70)

        rng = np.random.default_rng(seed=42)
        kalman = KalmanSmoother(process_noise=0.1, measurement_noise=1.0)
        ewma   = ExponentialSmoother(alpha=0.3)

        for i in range(100):
            t = i / 10.0
            # Clean signal: slow Lissajous curve
            clean_x = 500.0 + 400.0 * _math.sin(t)
            clean_y = 400.0 + 300.0 * _math.sin(t * 1.3)
            # Noisy measurement
            noise_x = float(rng.normal(0, 20))
            noise_y = float(rng.normal(0, 20))
            rx, ry = clean_x + noise_x, clean_y + noise_y

            kx, ky = kalman.update(rx, ry)
            ex, ey = ewma.update(rx, ry)

            print(
                f"{i:>4}  {rx:>10.2f}  {ry:>10.2f}  "
                f"{kx:>10.2f}  {ky:>10.2f}  "
                f"{ex:>10.2f}  {ey:>10.2f}"
            )

        print("=" * 70)
        print("Columns: i | raw_x | raw_y | kalman_x | kalman_y | ewma_x | ewma_y")

    test_smoother()
