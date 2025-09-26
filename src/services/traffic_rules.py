"""
Traffic rule engine and lane management for violation detection.
"""
import logging
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import cv2
from dataclasses import dataclass
from enum import Enum

from src.models.data_models import TrafficRule, LaneConfiguration, DetectionResult
from config.settings import settings


logger = logging.getLogger(__name__)


class ViolationType(Enum):
    """Types of traffic violations."""
    RED_LIGHT = "red_light"
    WRONG_WAY = "wrong_way"
    SPEED_LIMIT = "speed_limit"
    LANE_VIOLATION = "lane_violation"


class TrafficLightState(Enum):
    """Traffic light states."""
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNKNOWN = "unknown"


@dataclass
class LaneInfo:
    """Information about a traffic lane."""
    lane_id: str
    lane_mask: np.ndarray
    allowed_directions: List[str]
    speed_limit: Optional[float] = None
    traffic_light_position: Optional[Tuple[int, int]] = None
    entry_line: Optional[np.ndarray] = None  # Line coordinates for entry detection
    exit_line: Optional[np.ndarray] = None   # Line coordinates for exit detection


class LaneManager:
    """Manages lane definitions and boundaries for violation detection."""
    
    def __init__(self):
        """Initialize lane manager."""
        self.lanes: Dict[str, LaneInfo] = {}
        self.frame_shape: Optional[Tuple[int, int]] = None
        
    def add_lane(self, lane_config: LaneConfiguration) -> bool:
        """Add a lane configuration.
        
        Args:
            lane_config: Lane configuration to add
            
        Returns:
            True if lane added successfully, False otherwise
        """
        try:
            lane_info = LaneInfo(
                lane_id=lane_config.lane_id,
                lane_mask=lane_config.lane_mask.copy(),
                allowed_directions=lane_config.allowed_directions.copy(),
                traffic_light_position=lane_config.traffic_light_position
            )
            
            self.lanes[lane_config.lane_id] = lane_info
            
            # Update frame shape if not set
            if self.frame_shape is None:
                self.frame_shape = lane_config.lane_mask.shape
            
            logger.info(f"Added lane {lane_config.lane_id} with directions: {lane_config.allowed_directions}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding lane {lane_config.lane_id}: {e}")
            return False
    
    def remove_lane(self, lane_id: str) -> bool:
        """Remove a lane configuration.
        
        Args:
            lane_id: ID of lane to remove
            
        Returns:
            True if lane removed successfully, False otherwise
        """
        if lane_id in self.lanes:
            del self.lanes[lane_id]
            logger.info(f"Removed lane {lane_id}")
            return True
        else:
            logger.warning(f"Lane {lane_id} not found")
            return False
    
    def get_lane_for_position(self, x: int, y: int) -> Optional[str]:
        """Get lane ID for a given position.
        
        Args:
            x: X coordinate
            y: Y coordinate
            
        Returns:
            Lane ID if position is in a lane, None otherwise
        """
        for lane_id, lane_info in self.lanes.items():
            if (0 <= y < lane_info.lane_mask.shape[0] and 
                0 <= x < lane_info.lane_mask.shape[1] and
                lane_info.lane_mask[y, x] > 0):
                return lane_id
        return None
    
    def get_lane_for_bbox(self, bbox: Tuple[int, int, int, int]) -> Optional[str]:
        """Get lane ID for a bounding box (uses center point).
        
        Args:
            bbox: Bounding box as (x1, y1, x2, y2)
            
        Returns:
            Lane ID if bbox center is in a lane, None otherwise
        """
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        return self.get_lane_for_position(center_x, center_y)
    
    def get_allowed_directions(self, lane_id: str) -> List[str]:
        """Get allowed directions for a lane.
        
        Args:
            lane_id: Lane identifier
            
        Returns:
            List of allowed directions
        """
        if lane_id in self.lanes:
            return self.lanes[lane_id].allowed_directions.copy()
        return []
    
    def create_lane_mask_from_polygon(self, lane_id: str, polygon_points: List[Tuple[int, int]], 
                                    frame_shape: Tuple[int, int]) -> bool:
        """Create lane mask from polygon points.
        
        Args:
            lane_id: Lane identifier
            polygon_points: List of (x, y) points defining the lane polygon
            frame_shape: Frame shape as (height, width)
            
        Returns:
            True if mask created successfully, False otherwise
        """
        try:
            mask = np.zeros(frame_shape, dtype=np.uint8)
            points = np.array(polygon_points, dtype=np.int32)
            cv2.fillPoly(mask, [points], 255)
            
            if lane_id in self.lanes:
                self.lanes[lane_id].lane_mask = mask
            else:
                # Create new lane info
                lane_info = LaneInfo(
                    lane_id=lane_id,
                    lane_mask=mask,
                    allowed_directions=["north"]  # Default direction
                )
                self.lanes[lane_id] = lane_info
            
            self.frame_shape = frame_shape
            logger.info(f"Created polygon mask for lane {lane_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating lane mask for {lane_id}: {e}")
            return False
    
    def visualize_lanes(self, frame: np.ndarray) -> np.ndarray:
        """Visualize lanes on a frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with lane visualizations
        """
        vis_frame = frame.copy()
        
        # Define colors for different lanes
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
        
        for i, (lane_id, lane_info) in enumerate(self.lanes.items()):
            color = colors[i % len(colors)]
            
            # Create colored overlay
            overlay = np.zeros_like(vis_frame)
            overlay[lane_info.lane_mask > 0] = color
            
            # Blend with original frame
            vis_frame = cv2.addWeighted(vis_frame, 0.8, overlay, 0.2, 0)
            
            # Add lane label
            # Find centroid of lane mask
            moments = cv2.moments(lane_info.lane_mask)
            if moments["m00"] != 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
                cv2.putText(vis_frame, lane_id, (cx - 20, cy), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis_frame


class TrafficRuleEngine:
    """Engine for defining and enforcing traffic rules."""
    
    def __init__(self, lane_manager: LaneManager):
        """Initialize traffic rule engine.
        
        Args:
            lane_manager: Lane manager instance
        """
        self.lane_manager = lane_manager
        self.rules: Dict[str, TrafficRule] = {}
        self.violation_history: List[Dict] = []
        
        # Load default rules
        self._load_default_rules()
    
    def _load_default_rules(self):
        """Load default traffic rules from settings."""
        if settings.RED_LIGHT_VIOLATION_ENABLED:
            self.add_rule(TrafficRule(
                rule_id="red_light_default",
                rule_type="red_light",
                parameters={
                    "grace_period": 2.0,  # seconds
                    "min_confidence": 0.7
                },
                enabled=True
            ))
        
        if settings.WRONG_WAY_VIOLATION_ENABLED:
            self.add_rule(TrafficRule(
                rule_id="wrong_way_default",
                rule_type="wrong_way",
                parameters={
                    "min_track_length": 5,  # minimum detections to confirm direction
                    "direction_threshold": 0.8  # confidence threshold for direction
                },
                enabled=True
            ))
    
    def add_rule(self, rule: TrafficRule) -> bool:
        """Add a traffic rule.
        
        Args:
            rule: Traffic rule to add
            
        Returns:
            True if rule added successfully, False otherwise
        """
        try:
            self.rules[rule.rule_id] = rule
            logger.info(f"Added traffic rule: {rule.rule_id} ({rule.rule_type})")
            return True
        except Exception as e:
            logger.error(f"Error adding rule {rule.rule_id}: {e}")
            return False
    
    def remove_rule(self, rule_id: str) -> bool:
        """Remove a traffic rule.
        
        Args:
            rule_id: ID of rule to remove
            
        Returns:
            True if rule removed successfully, False otherwise
        """
        if rule_id in self.rules:
            del self.rules[rule_id]
            logger.info(f"Removed traffic rule: {rule_id}")
            return True
        else:
            logger.warning(f"Rule {rule_id} not found")
            return False
    
    def enable_rule(self, rule_id: str) -> bool:
        """Enable a traffic rule.
        
        Args:
            rule_id: ID of rule to enable
            
        Returns:
            True if rule enabled successfully, False otherwise
        """
        if rule_id in self.rules:
            self.rules[rule_id].enabled = True
            logger.info(f"Enabled traffic rule: {rule_id}")
            return True
        else:
            logger.warning(f"Rule {rule_id} not found")
            return False
    
    def disable_rule(self, rule_id: str) -> bool:
        """Disable a traffic rule.
        
        Args:
            rule_id: ID of rule to disable
            
        Returns:
            True if rule disabled successfully, False otherwise
        """
        if rule_id in self.rules:
            self.rules[rule_id].enabled = False
            logger.info(f"Disabled traffic rule: {rule_id}")
            return True
        else:
            logger.warning(f"Rule {rule_id} not found")
            return False
    
    def check_wrong_way_violation(self, detection: DetectionResult, 
                                 vehicle_direction: str, lane_id: str) -> Optional[Dict]:
        """Check for wrong-way driving violation.
        
        Args:
            detection: Vehicle detection
            vehicle_direction: Direction of vehicle movement
            lane_id: Lane where vehicle is detected
            
        Returns:
            Violation information if violation detected, None otherwise
        """
        # Find applicable wrong-way rules
        wrong_way_rules = [rule for rule in self.rules.values() 
                          if rule.rule_type == "wrong_way" and rule.enabled]
        
        if not wrong_way_rules:
            return None
        
        # Get allowed directions for the lane
        allowed_directions = self.lane_manager.get_allowed_directions(lane_id)
        if not allowed_directions:
            return None
        
        # Check if vehicle direction matches any allowed direction
        if vehicle_direction and vehicle_direction not in allowed_directions:
            # Wrong-way violation detected
            rule = wrong_way_rules[0]  # Use first applicable rule
            
            violation_info = {
                "violation_type": ViolationType.WRONG_WAY.value,
                "rule_id": rule.rule_id,
                "detection": detection,
                "lane_id": lane_id,
                "vehicle_direction": vehicle_direction,
                "allowed_directions": allowed_directions,
                "confidence": detection.confidence,
                "parameters": rule.parameters
            }
            
            logger.warning(f"Wrong-way violation detected: vehicle going {vehicle_direction} "
                          f"in lane {lane_id} (allowed: {allowed_directions})")
            return violation_info
        
        return None
    
    def check_red_light_violation(self, detection: DetectionResult, 
                                 traffic_light_state: TrafficLightState, 
                                 lane_id: str) -> Optional[Dict]:
        """Check for red light violation.
        
        Args:
            detection: Vehicle detection
            traffic_light_state: Current traffic light state
            lane_id: Lane where vehicle is detected
            
        Returns:
            Violation information if violation detected, None otherwise
        """
        # Find applicable red light rules
        red_light_rules = [rule for rule in self.rules.values() 
                          if rule.rule_type == "red_light" and rule.enabled]
        
        if not red_light_rules:
            return None
        
        # Check if traffic light is red
        if traffic_light_state != TrafficLightState.RED:
            return None
        
        rule = red_light_rules[0]  # Use first applicable rule
        min_confidence = rule.parameters.get("min_confidence", 0.7)
        
        # Check if detection confidence meets threshold
        if detection.confidence < min_confidence:
            return None
        
        # Red light violation detected
        violation_info = {
            "violation_type": ViolationType.RED_LIGHT.value,
            "rule_id": rule.rule_id,
            "detection": detection,
            "lane_id": lane_id,
            "traffic_light_state": traffic_light_state.value,
            "confidence": detection.confidence,
            "parameters": rule.parameters
        }
        
        logger.warning(f"Red light violation detected: vehicle in lane {lane_id} "
                      f"with confidence {detection.confidence}")
        return violation_info
    
    def get_active_rules(self) -> List[TrafficRule]:
        """Get list of active (enabled) rules.
        
        Returns:
            List of enabled traffic rules
        """
        return [rule for rule in self.rules.values() if rule.enabled]
    
    def get_rule_stats(self) -> Dict[str, Any]:
        """Get statistics about traffic rules.
        
        Returns:
            Dictionary with rule statistics
        """
        total_rules = len(self.rules)
        enabled_rules = len([rule for rule in self.rules.values() if rule.enabled])
        
        rule_types = {}
        for rule in self.rules.values():
            rule_types[rule.rule_type] = rule_types.get(rule.rule_type, 0) + 1
        
        return {
            "total_rules": total_rules,
            "enabled_rules": enabled_rules,
            "disabled_rules": total_rules - enabled_rules,
            "rule_types": rule_types,
            "violation_history_count": len(self.violation_history)
        }