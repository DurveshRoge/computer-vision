"""
Core data models for the traffic violation detection system.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Tuple, Optional, Dict, Any
import numpy as np


@dataclass
class DetectionResult:
    """Represents a vehicle detection result."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    timestamp: datetime
    frame_id: str
    track_id: Optional[int] = None
    
    def __post_init__(self):
        """Validate detection result data."""
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Confidence must be between 0 and 1, got {self.confidence}")
        if len(self.bbox) != 4:
            raise ValueError(f"Bbox must have 4 coordinates, got {len(self.bbox)}")
        if self.bbox[0] >= self.bbox[2] or self.bbox[1] >= self.bbox[3]:
            raise ValueError("Invalid bbox coordinates: x1 >= x2 or y1 >= y2")


@dataclass
class ViolationEvent:
    """Represents a traffic violation event."""
    violation_id: str
    violation_type: str  # "red_light", "wrong_way"
    vehicle_detection: DetectionResult
    snapshot_path: str
    confidence: float
    timestamp: datetime
    camera_id: str
    explanation_path: Optional[str] = None
    track_id: Optional[int] = None
    
    def __post_init__(self):
        """Validate violation event data."""
        valid_types = ["red_light", "wrong_way"]
        if self.violation_type not in valid_types:
            raise ValueError(f"Invalid violation type: {self.violation_type}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"Confidence must be between 0 and 1, got {self.confidence}")


@dataclass
class ExplanationResult:
    """Represents an explanation for a model decision."""
    explanation_type: str  # "shap", "lime"
    feature_importance: np.ndarray
    visualization_path: str
    confidence_contribution: Dict[str, float]
    timestamp: datetime
    
    def __post_init__(self):
        """Validate explanation result data."""
        valid_types = ["shap", "lime"]
        if self.explanation_type not in valid_types:
            raise ValueError(f"Invalid explanation type: {self.explanation_type}")


@dataclass
class RobustnessMetrics:
    """Represents adversarial robustness evaluation metrics."""
    attack_type: str
    detection_failure_rate: float
    false_positive_rate: float
    map_drop_percentage: float
    confidence_shift: float
    evaluation_timestamp: datetime
    
    def __post_init__(self):
        """Validate robustness metrics."""
        if not (0.0 <= self.detection_failure_rate <= 1.0):
            raise ValueError("Detection failure rate must be between 0 and 1")
        if not (0.0 <= self.false_positive_rate <= 1.0):
            raise ValueError("False positive rate must be between 0 and 1")


@dataclass
class TrafficRule:
    """Represents a traffic rule configuration."""
    rule_id: str
    rule_type: str  # "red_light", "wrong_way", "speed_limit"
    parameters: Dict[str, Any]
    enabled: bool = True
    
    def __post_init__(self):
        """Validate traffic rule."""
        valid_types = ["red_light", "wrong_way", "speed_limit"]
        if self.rule_type not in valid_types:
            raise ValueError(f"Invalid rule type: {self.rule_type}")


@dataclass
class LaneConfiguration:
    """Represents lane configuration for violation detection."""
    lane_id: str
    lane_mask: np.ndarray
    allowed_directions: list
    traffic_light_position: Optional[Tuple[int, int]] = None
    
    def __post_init__(self):
        """Validate lane configuration."""
        if len(self.lane_mask.shape) != 2:
            raise ValueError("Lane mask must be a 2D array")
        if not self.allowed_directions:
            raise ValueError("At least one allowed direction must be specified")