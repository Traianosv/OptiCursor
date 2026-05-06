import pytest
import numpy as np
from core.calibration import CalibrationSession

def test_calibration_matrix_computation():
    # Setup a simple calibration session
    points = [(0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9), (0.5, 0.5)]
    session = CalibrationSession(1920, 1080, points)
    session.start()
    
    # Simulate perfect linear gaze inputs
    simulated_inputs = [
        (0.2, 0.2), # corresponds to (0.1, 0.1)
        (0.8, 0.2), # corresponds to (0.9, 0.1)
        (0.2, 0.8), # corresponds to (0.1, 0.9)
        (0.8, 0.8), # corresponds to (0.9, 0.9)
        (0.5, 0.5)  # corresponds to (0.5, 0.5)
    ]
    
    for x, y in simulated_inputs:
        is_complete = False
        for _ in range(30):
            is_complete = session.record_sample(x, y)
    
    assert is_complete == True
    
    # Compute the matrix
    profile = session.compute_mapping()
    assert profile is not None
    assert profile.mapping_matrix is not None
    
    # Verify mapping works for the center point
    matrix = np.array(profile.mapping_matrix)
    pt = np.array([0.5, 0.5, 1.0])
    mapped = matrix @ pt
    mapped = mapped / mapped[2]
    
    # It should map to screen coordinates (0.5 * 1920, 0.5 * 1080) -> (960, 540)
    assert abs(mapped[0] - 960) < 10.0
    assert abs(mapped[1] - 540) < 10.0
