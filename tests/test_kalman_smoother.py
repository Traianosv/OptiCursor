import pytest
from core.smoother import KalmanSmoother
import numpy as np

def test_kalman_variance_reduction():
    smoother = KalmanSmoother(process_noise=0.1, measurement_noise=10.0)
    
    # Simulate a stationary target at (100, 100) with noise
    true_x, true_y = 100.0, 100.0
    measurements = []
    
    np.random.seed(42)
    for _ in range(50):
        mx = true_x + np.random.normal(0, 5.0)
        my = true_y + np.random.normal(0, 5.0)
        measurements.append((mx, my))
        
    smoothed = []
    for mx, my in measurements:
        sx, sy = smoother.update(mx, my)
        smoothed.append((sx, sy))
        
    # Calculate variances
    meas_var = np.var([m[0] for m in measurements])
    smooth_var = np.var([s[0] for s in smoothed[10:]]) # Ignore initialization phase
    
    # The smoothed variance should be significantly lower than the measurement variance
    assert smooth_var < meas_var
    assert smooth_var < 5.0

def test_kalman_reset():
    smoother = KalmanSmoother()
    sx1, sy1 = smoother.update(500, 500)
    smoother.reset()
    sx2, sy2 = smoother.update(100, 100)
    # After reset, it should instantly jump to the new measurement rather than slowly transitioning
    assert abs(sx2 - 100) < 5.0
