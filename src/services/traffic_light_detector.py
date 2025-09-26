"""
Traffic light detection service for identifying signal states.
"""
import logging
from typing import Optional, Tuple, List
import numpy as np
import cv2
from enum import Enum

from src.services.traffic_rules import TrafficLightState


logger = logging.getLogger(__name__)


class TrafficLightDetector:
    """Detects traffic light states using color-based detection and CNN approach."""
    
    def __init__(self, method: str = "color"):
        """Initialize traffic light detector.
        
        Args:
            method: Detection method ("color" or "cnn")
        """
        self.method = method
        self.light_positions = {}  # Store known traffic light positions
        
        # Color ranges for HSV color space
        self.color_ranges = {
            'red': [(0, 50, 50), (10, 255, 255), (170, 50, 50), (180, 255, 255)],
            'yellow': [(15, 50, 50), (35, 255, 255)],
            'green': [(40, 50, 50), (80, 255, 255)]
        }
        
        logger.info(f"TrafficLightDetector initialized with method: {method}")
    
    def add_light_position(self, light_id: str, position: Tuple[int, int], 
                          roi_size: Tuple[int, int] = (100, 200)):
        """Add a known traffic light position.
        
        Args:
            light_id: Unique identifier for the traffic light
            position: (x, y) center position of the traffic light
            roi_size: (width, height) of the region of interest around the light
        """
        self.light_positions[light_id] = {
            'position': position,
            'roi_size': roi_size
        }
        logger.info(f"Added traffic light {light_id} at position {position}")
    
    def detect_light_state(self, frame: np.ndarray, light_id: str = None, 
                          position: Tuple[int, int] = None) -> TrafficLightState:
        """Detect traffic light state in frame.
        
        Args:
            frame: Input frame
            light_id: ID of known traffic light position
            position: Manual position specification (x, y)
            
        Returns:
            Detected traffic light state
        """
        if light_id and light_id in self.light_positions:
            light_info = self.light_positions[light_id]
            roi = self._extract_roi(frame, light_info['position'], light_info['roi_size'])
        elif position:
            roi = self._extract_roi(frame, position, (100, 200))
        else:
            # Try to detect traffic light automatically
            roi = self._auto_detect_traffic_light(frame)
            if roi is None:
                return TrafficLightState.UNKNOWN
        
        if self.method == "color":
            return self._detect_by_color(roi)
        elif self.method == "cnn":
            return self._detect_by_cnn(roi)
        else:
            return TrafficLightState.UNKNOWN
    
    def _extract_roi(self, frame: np.ndarray, center: Tuple[int, int], 
                    size: Tuple[int, int]) -> np.ndarray:
        """Extract region of interest around traffic light.
        
        Args:
            frame: Input frame
            center: Center position (x, y)
            size: ROI size (width, height)
            
        Returns:
            Extracted ROI
        """
        x, y = center
        w, h = size
        
        # Calculate ROI bounds
        x1 = max(0, x - w // 2)
        y1 = max(0, y - h // 2)
        x2 = min(frame.shape[1], x + w // 2)
        y2 = min(frame.shape[0], y + h // 2)
        
        return frame[y1:y2, x1:x2]
    
    def _detect_by_color(self, roi: np.ndarray) -> TrafficLightState:
        """Detect traffic light state using color analysis.
        
        Args:
            roi: Region of interest containing traffic light
            
        Returns:
            Detected traffic light state
        """
        if roi is None or roi.size == 0:
            return TrafficLightState.UNKNOWN
        
        # Convert to HSV for better color detection
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Apply Gaussian blur to reduce noise
        hsv = cv2.GaussianBlur(hsv, (5, 5), 0)
        
        color_scores = {}
        
        # Check for red (handle wrap-around in HSV)
        red_mask1 = cv2.inRange(hsv, np.array(self.color_ranges['red'][0]), 
                               np.array(self.color_ranges['red'][1]))
        red_mask2 = cv2.inRange(hsv, np.array(self.color_ranges['red'][2]), 
                               np.array(self.color_ranges['red'][3]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        color_scores['red'] = cv2.countNonZero(red_mask)
        
        # Check for yellow
        yellow_mask = cv2.inRange(hsv, np.array(self.color_ranges['yellow'][0]), 
                                 np.array(self.color_ranges['yellow'][1]))
        color_scores['yellow'] = cv2.countNonZero(yellow_mask)
        
        # Check for green
        green_mask = cv2.inRange(hsv, np.array(self.color_ranges['green'][0]), 
                                np.array(self.color_ranges['green'][1]))
        color_scores['green'] = cv2.countNonZero(green_mask)
        
        # Determine dominant color
        if max(color_scores.values()) < 50:  # Minimum threshold
            return TrafficLightState.UNKNOWN
        
        dominant_color = max(color_scores, key=color_scores.get)
        
        # Map color to traffic light state
        color_to_state = {
            'red': TrafficLightState.RED,
            'yellow': TrafficLightState.YELLOW,
            'green': TrafficLightState.GREEN
        }
        
        detected_state = color_to_state.get(dominant_color, TrafficLightState.UNKNOWN)
        logger.debug(f"Detected traffic light state: {detected_state.value} "
                    f"(scores: {color_scores})")
        
        return detected_state
    
    def _detect_by_cnn(self, roi: np.ndarray) -> TrafficLightState:
        """Detect traffic light state using CNN approach.
        
        Args:
            roi: Region of interest containing traffic light
            
        Returns:
            Detected traffic light state
        """
        # Placeholder for CNN-based detection
        # In a full implementation, this would use a trained CNN model
        logger.warning("CNN-based traffic light detection not implemented. "
                      "Falling back to color detection.")
        return self._detect_by_color(roi)
    
    def _auto_detect_traffic_light(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """Automatically detect traffic light in frame.
        
        Args:
            frame: Input frame
            
        Returns:
            ROI containing traffic light or None if not found
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create masks for traffic light colors
        red_mask1 = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([170, 50, 50]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        yellow_mask = cv2.inRange(hsv, np.array([15, 50, 50]), np.array([35, 255, 255]))
        green_mask = cv2.inRange(hsv, np.array([40, 50, 50]), np.array([80, 255, 255]))
        
        # Combine all color masks
        combined_mask = cv2.bitwise_or(cv2.bitwise_or(red_mask, yellow_mask), green_mask)
        
        # Find contours
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        # Find the largest contour (likely the traffic light)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Expand ROI slightly
        margin = 20
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(frame.shape[1], x + w + margin)
        y2 = min(frame.shape[0], y + h + margin)
        
        return frame[y1:y2, x1:x2]
    
    def visualize_detection(self, frame: np.ndarray, light_id: str = None, 
                           position: Tuple[int, int] = None) -> np.ndarray:
        """Visualize traffic light detection on frame.
        
        Args:
            frame: Input frame
            light_id: ID of known traffic light
            position: Manual position specification
            
        Returns:
            Frame with visualization
        """
        vis_frame = frame.copy()
        
        # Detect traffic light state
        state = self.detect_light_state(frame, light_id, position)
        
        # Get position for visualization
        if light_id and light_id in self.light_positions:
            pos = self.light_positions[light_id]['position']
            size = self.light_positions[light_id]['roi_size']
        elif position:
            pos = position
            size = (100, 200)
        else:
            # Try to find traffic light automatically
            roi = self._auto_detect_traffic_light(frame)
            if roi is not None:
                # For auto-detection, we'd need to track the position
                # For now, just return the original frame
                return vis_frame
            else:
                return vis_frame
        
        # Draw ROI rectangle
        x, y = pos
        w, h = size
        x1, y1 = x - w // 2, y - h // 2
        x2, y2 = x + w // 2, y + h // 2
        
        # Color based on detected state
        color_map = {
            TrafficLightState.RED: (0, 0, 255),
            TrafficLightState.YELLOW: (0, 255, 255),
            TrafficLightState.GREEN: (0, 255, 0),
            TrafficLightState.UNKNOWN: (128, 128, 128)
        }
        
        color = color_map.get(state, (128, 128, 128))
        
        # Draw rectangle and label
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis_frame, f"Light: {state.value.upper()}", 
                   (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return vis_frame
    
    def get_detection_stats(self) -> dict:
        """Get traffic light detection statistics.
        
        Returns:
            Dictionary with detection statistics
        """
        return {
            "method": self.method,
            "known_lights": len(self.light_positions),
            "light_positions": list(self.light_positions.keys())
        }