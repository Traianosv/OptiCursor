import pytest
from core.blink import BlinkDetector, BlinkEvent
import time
from unittest.mock import patch

@patch("time.monotonic")
def test_blink_cooldown(mock_monotonic):
    detector = BlinkDetector(ear_threshold=0.21, min_blink_ms=50, max_blink_ms=300)
    
    t0 = 1000.0
    
    # Not blinking
    mock_monotonic.return_value = t0
    detector.update(0.3)
    
    # Blink 1
    mock_monotonic.return_value = t0 + 0.1
    detector.update(0.1) # closing
    mock_monotonic.return_value = t0 + 0.15
    detector.update(0.1) # closed
    mock_monotonic.return_value = t0 + 0.2
    detector.update(0.3) # CLOSED -> OPENING
    
    mock_monotonic.return_value = t0 + 0.25
    detector.update(0.3) # OPENING -> OPEN, finalizes blink (duration=150ms)
    
    # Not blinking
    mock_monotonic.return_value = t0 + 0.4
    detector.update(0.3)
    
    # Blink 2
    mock_monotonic.return_value = t0 + 0.5
    detector.update(0.1) # closing
    mock_monotonic.return_value = t0 + 0.55
    detector.update(0.1) # closed
    mock_monotonic.return_value = t0 + 0.6
    detector.update(0.3) # CLOSED -> OPENING
    
    mock_monotonic.return_value = t0 + 0.65
    event = detector.update(0.3) # OPENING -> OPEN, finalizes blink (duration=150ms)
    
    # event should be NONE right now because triple window hasn't expired
    assert event == BlinkEvent.NONE
    
    # Wait for a bit to pass the triple window (1.0s). t0+1.2 > t0+0.1+1.0
    mock_monotonic.return_value = t0 + 1.2
    matured_event = detector.update(0.3)
    
    # event should be DOUBLE now!
    assert matured_event == BlinkEvent.DOUBLE
    
    # Blink during cooldown
    mock_monotonic.return_value = t0 + 1.3
    detector.update(0.1)
    mock_monotonic.return_value = t0 + 1.35
    detector.update(0.1)
    mock_monotonic.return_value = t0 + 1.4
    event_during_cooldown = detector.update(0.3)
    
    # Should be NONE because of cooldown
    assert event_during_cooldown == BlinkEvent.NONE

def test_reset_clears_state():
    detector = BlinkDetector(ear_threshold=0.21)
    detector.update(0.1)
    detector.reset()
    assert detector._state.name == "OPEN"
    assert len(detector._buffer) == 0
