"""
Main violation detection service that combines tracking, rules, and signal detection.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from datetime import datetime
import uuid

from src.models.data_models import DetectionResult, ViolationEvent
from src.services.traffic_rules import TrafficRuleEngine, LaneManager, TrafficLightState
from src.services.traffic_light_detector import TrafficLightDetector
from src.services.vehicle_tracker import VehicleTracker


logger = logging.getLogger(__name__)


class ViolationDetector:
    """Main violation detection logic that combines tracking, rules, and signal detection."""
    
    def __init__(self, lane_manager: LaneManager, traffic_rules: TrafficRuleEngine,
                 vehicle_tracker: VehicleTracker = None):
        """Initialize violation detector.
        
        Args:
            lane_manager: Lane management system
            traffic_rules: Traffic rule engine
            vehicle_tracker: Vehicle tracking system (optional)
        """
        self.lane_manager = lane_manager
        self.traffic_rules = traffic_rules
        self.vehicle_tracker = vehicle_tracker
        self.traffic_light_detector = TrafficLightDetector()
        
        # Violation tracking
        self.detected_violations = []
        self.violation_history = {}  # Track violations per vehicle
        self.frame_count = 0
        
        # Configuration
        self.min_track_length_for_direction = 5
        self.violation_cooldown_frames = 30  # Prevent duplicate violations
        
        logger.info("ViolationDetector initialized")
    
    def detect_violations(self, detections: List[DetectionResult], 
                         frame: np.ndarray, camera_id: str = "default") -> List[ViolationEvent]:
        """Detect violations in the given detections.
        
        Args:
            detections: List of detection results
            frame: Current frame for context
            camera_id: Camera identifier
            
        Returns:
            List of detected violation events
        """
        violations = []
        self.frame_count += 1
        
        for detection in detections:
            # Skip detections without track IDs if tracker is available
            if self.vehicle_tracker and detection.track_id is None:
                continue
            
            # Get lane for detection
            lane_id = self.lane_manager.get_lane_for_bbox(detection.bbox)
            if lane_id is None:
                continue  # Detection not in any monitored lane
            
            # Check for violations
            violation_checks = [
                self._check_red_light_violation,
                self._check_wrong_way_violation,
                self._check_speed_violation
            ]
            
            for check_func in violation_checks:
                violation = check_func(detection, frame, lane_id, camera_id)
                if violation:
                    # Check for duplicate violations (cooldown period)
                    if not self._is_duplicate_violation(violation):
                        violations.append(violation)
                        self._record_violation(violation)
        
        logger.debug(f"Frame {self.frame_count}: Detected {len(violations)} violations")
        return violations
    
    def _check_red_light_violation(self, detection: DetectionResult, frame: np.ndarray,
                                  lane_id: str, camera_id: str) -> Optional[ViolationEvent]:
        """Check for red light violation.
        
        Args:
            detection: Vehicle detection
            frame: Current frame
            lane_id: Lane identifier
            camera_id: Camera identifier
            
        Returns:
            ViolationEvent if violation detected, None otherwise
        """
        # Get traffic light position for this lane
        lane_info = self.lane_manager.lanes.get(lane_id)
        if not lane_info or not lane_info.traffic_light_position:
            return None
        
        # Detect traffic light state
        light_state = self.traffic_light_detector.detect_light_state(
            frame, position=lane_info.traffic_light_position
        )
        
        if light_state != TrafficLightState.RED:
            return None
        
        # Check if vehicle is in violation zone (crossing the stop line during red)
        violation_info = self.traffic_rules.check_red_light_violation(
            detection, light_state, lane_id
        )
        
        if violation_info:
            # Create violation event
            violation_event = ViolationEvent(
                violation_id=str(uuid.uuid4()),
                violation_type="red_light",
                vehicle_detection=detection,
                snapshot_path="",  # Will be set by snapshot service
                confidence=detection.confidence,
                timestamp=detection.timestamp,
                camera_id=camera_id,
                track_id=detection.track_id
            )
            
            logger.warning(f"Red light violation detected: Track {detection.track_id} "
                          f"in lane {lane_id}")
            return violation_event
        
        return None
    
    def _check_wrong_way_violation(self, detection: DetectionResult, frame: np.ndarray,
                                  lane_id: str, camera_id: str) -> Optional[ViolationEvent]:
        """Check for wrong-way driving violation.
        
        Args:
            detection: Vehicle detection
            frame: Current frame
            lane_id: Lane identifier
            camera_id: Camera identifier
            
        Returns:
            ViolationEvent if violation detected, None otherwise
        """
        if not self.vehicle_tracker or detection.track_id is None:
            return None
        
        # Get track history to determine direction
        track_history = self.vehicle_tracker.get_track_history(detection.track_id)
        if len(track_history) < self.min_track_length_for_direction:
            return None  # Not enough history to determine direction
        
        # Get vehicle direction
        direction = self.vehicle_tracker.get_track_direction(detection.track_id)
        if not direction:
            return None
        
        # Check for wrong-way violation
        violation_info = self.traffic_rules.check_wrong_way_violation(
            detection, direction, lane_id
        )
        
        if violation_info:
            # Create violation event
            violation_event = ViolationEvent(
                violation_id=str(uuid.uuid4()),
                violation_type="wrong_way",
                vehicle_detection=detection,
                snapshot_path="",  # Will be set by snapshot service
                confidence=detection.confidence,
                timestamp=detection.timestamp,
                camera_id=camera_id,
                track_id=detection.track_id
            )
            
            logger.warning(f"Wrong-way violation detected: Track {detection.track_id} "
                          f"going {direction} in lane {lane_id}")
            return violation_event
        
        return None
    
    def _check_speed_violation(self, detection: DetectionResult, frame: np.ndarray,
                              lane_id: str, camera_id: str) -> Optional[ViolationEvent]:
        """Check for speed limit violation.
        
        Args:
            detection: Vehicle detection
            frame: Current frame
            lane_id: Lane identifier
            camera_id: Camera identifier
            
        Returns:
            ViolationEvent if violation detected, None otherwise
        """
        # Speed violation detection would require:
        # 1. Known speed limits for lanes
        # 2. Calibrated camera parameters for distance measurement
        # 3. Accurate velocity calculation from tracking
        
        # For now, this is a placeholder
        # In a full implementation, you would:
        # - Get lane speed limit
        # - Calculate vehicle speed from tracking data
        # - Compare against speed limit with tolerance
        
        return None
    
    def _is_duplicate_violation(self, violation: ViolationEvent) -> bool:
        """Check if this is a duplicate violation within cooldown period.
        
        Args:
            violation: Violation event to check
            
        Returns:
            True if this is a duplicate violation, False otherwise
        """
        if violation.track_id is None:
            return False
        
        track_id = violation.track_id
        violation_type = violation.violation_type
        
        # Check violation history for this track
        if track_id in self.violation_history:
            track_violations = self.violation_history[track_id]
            
            # Look for recent violations of the same type
            for prev_violation in track_violations:
                if (prev_violation['type'] == violation_type and
                    self.frame_count - prev_violation['frame'] < self.violation_cooldown_frames):
                    return True
        
        return False
    
    def _record_violation(self, violation: ViolationEvent) -> None:
        """Record violation in history.
        
        Args:
            violation: Violation event to record
        """
        self.detected_violations.append(violation)
        
        if violation.track_id is not None:
            track_id = violation.track_id
            
            if track_id not in self.violation_history:
                self.violation_history[track_id] = []
            
            self.violation_history[track_id].append({
                'type': violation.violation_type,
                'frame': self.frame_count,
                'timestamp': violation.timestamp,
                'violation_id': violation.violation_id
            })
    
    def get_violation_summary(self) -> Dict[str, Any]:
        """Get summary of detected violations.
        
        Returns:
            Dictionary with violation statistics
        """
        total_violations = len(self.detected_violations)
        
        # Count by type
        violation_types = {}
        for violation in self.detected_violations:
            vtype = violation.violation_type
            violation_types[vtype] = violation_types.get(vtype, 0) + 1
        
        # Count by camera
        camera_violations = {}
        for violation in self.detected_violations:
            camera = violation.camera_id
            camera_violations[camera] = camera_violations.get(camera, 0) + 1
        
        # Recent violations (last 100 frames)
        recent_violations = [
            v for v in self.detected_violations
            if self.frame_count - self._get_violation_frame(v) < 100
        ]
        
        return {
            "total_violations": total_violations,
            "violation_types": violation_types,
            "camera_violations": camera_violations,
            "recent_violations": len(recent_violations),
            "frames_processed": self.frame_count,
            "unique_violating_tracks": len(self.violation_history)
        }
    
    def _get_violation_frame(self, violation: ViolationEvent) -> int:
        """Get frame number for a violation (approximate).
        
        Args:
            violation: Violation event
            
        Returns:
            Estimated frame number
        """
        # This is an approximation since we don't store frame numbers directly
        # In a full implementation, you might want to store frame numbers
        return self.frame_count
    
    def get_violations_for_track(self, track_id: int) -> List[Dict[str, Any]]:
        """Get all violations for a specific track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            List of violations for the track
        """
        return self.violation_history.get(track_id, [])
    
    def reset_violations(self) -> None:
        """Reset violation detection state."""
        self.detected_violations.clear()
        self.violation_history.clear()
        self.frame_count = 0
        logger.info("Violation detection state reset")
    
    def configure_detection_parameters(self, **kwargs) -> None:
        """Configure detection parameters.
        
        Args:
            **kwargs: Configuration parameters
        """
        if 'min_track_length_for_direction' in kwargs:
            self.min_track_length_for_direction = kwargs['min_track_length_for_direction']
        
        if 'violation_cooldown_frames' in kwargs:
            self.violation_cooldown_frames = kwargs['violation_cooldown_frames']
        
        logger.info(f"Updated violation detection parameters: {kwargs}")
    
    def add_traffic_light_position(self, lane_id: str, position: Tuple[int, int]) -> None:
        """Add traffic light position for a lane.
        
        Args:
            lane_id: Lane identifier
            position: Traffic light position (x, y)
        """
        if lane_id in self.lane_manager.lanes:
            self.lane_manager.lanes[lane_id].traffic_light_position = position
            self.traffic_light_detector.add_light_position(f"light_{lane_id}", position)
            logger.info(f"Added traffic light position for lane {lane_id}: {position}")
        else:
            logger.warning(f"Lane {lane_id} not found when adding traffic light position")
    
    def visualize_violations(self, frame: np.ndarray, 
                           violations: List[ViolationEvent]) -> np.ndarray:
        """Visualize violations on frame.
        
        Args:
            frame: Input frame
            violations: List of violations to visualize
            
        Returns:
            Frame with violation visualizations
        """
        vis_frame = frame.copy()
        
        for violation in violations:
            detection = violation.vehicle_detection
            x1, y1, x2, y2 = detection.bbox
            
            # Draw violation highlight
            color = (0, 0, 255)  # Red for violations
            thickness = 3
            
            # Draw thick red rectangle
            cv2.rectangle(vis_frame, (x1-2, y1-2), (x2+2, y2+2), color, thickness)
            
            # Add violation label
            label = f"VIOLATION: {violation.violation_type.upper()}"
            if violation.track_id:
                label += f" (ID: {violation.track_id})"
            
            # Calculate label position
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            label_y = y1 - 10 if y1 - 10 > label_size[1] else y2 + 20
            
            # Draw label background
            cv2.rectangle(vis_frame, (x1, label_y - label_size[1] - 5), 
                         (x1 + label_size[0], label_y + 5), color, -1)
            
            # Draw label text
            cv2.putText(vis_frame, label, (x1, label_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw confidence
            conf_label = f"Conf: {detection.confidence:.2f}"
            cv2.putText(vis_frame, conf_label, (x1, y2 + 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        return vis_frame