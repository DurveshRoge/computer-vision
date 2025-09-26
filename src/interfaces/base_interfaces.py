"""
Base interfaces for the traffic violation detection system.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np

from src.models.data_models import (
    DetectionResult, ViolationEvent, ExplanationResult, 
    RobustnessMetrics, TrafficRule, LaneConfiguration
)


class IVideoProcessor(ABC):
    """Interface for video processing components."""
    
    @abstractmethod
    def connect_stream(self, stream_url: str) -> bool:
        """Connect to a video stream."""
        pass
    
    @abstractmethod
    def get_next_frame(self) -> Optional[np.ndarray]:
        """Get the next frame from the video stream."""
        pass
    
    @abstractmethod
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess a frame for analysis."""
        pass
    
    @abstractmethod
    def disconnect_stream(self) -> None:
        """Disconnect from the video stream."""
        pass


class IVehicleDetector(ABC):
    """Interface for vehicle detection components."""
    
    @abstractmethod
    def load_model(self, model_path: str) -> bool:
        """Load the detection model."""
        pass
    
    @abstractmethod
    def detect_vehicles(self, frame: np.ndarray) -> List[DetectionResult]:
        """Detect vehicles in a frame."""
        pass
    
    @abstractmethod
    def get_confidence_threshold(self) -> float:
        """Get the current confidence threshold."""
        pass
    
    @abstractmethod
    def set_confidence_threshold(self, threshold: float) -> None:
        """Set the confidence threshold."""
        pass


class IViolationDetector(ABC):
    """Interface for violation detection components."""
    
    @abstractmethod
    def configure_rules(self, rules: List[TrafficRule]) -> None:
        """Configure traffic rules."""
        pass
    
    @abstractmethod
    def detect_violations(self, detections: List[DetectionResult], 
                         frame: np.ndarray) -> List[ViolationEvent]:
        """Detect violations in the given detections."""
        pass
    
    @abstractmethod
    def update_lane_masks(self, lane_config: List[LaneConfiguration]) -> None:
        """Update lane configuration."""
        pass


class IExplainer(ABC):
    """Interface for explainability components."""
    
    @abstractmethod
    def generate_explanation(self, frame: np.ndarray, 
                           detection: DetectionResult) -> ExplanationResult:
        """Generate explanation for a detection."""
        pass
    
    @abstractmethod
    def create_visualization(self, explanation: ExplanationResult) -> np.ndarray:
        """Create visualization for an explanation."""
        pass
    
    @abstractmethod
    def save_explanation(self, explanation: ExplanationResult, 
                        violation_id: str) -> bool:
        """Save explanation to storage."""
        pass


class IAdversarialTester(ABC):
    """Interface for adversarial testing components."""
    
    @abstractmethod
    def generate_attacks(self, frames: List[np.ndarray], 
                        attack_type: str) -> List[np.ndarray]:
        """Generate adversarial examples."""
        pass
    
    @abstractmethod
    def evaluate_robustness(self, clean_frames: List[np.ndarray], 
                          adversarial_frames: List[np.ndarray]) -> RobustnessMetrics:
        """Evaluate model robustness."""
        pass
    
    @abstractmethod
    def apply_defenses(self, frame: np.ndarray) -> np.ndarray:
        """Apply defensive measures to a frame."""
        pass


class IVehicleTracker(ABC):
    """Interface for vehicle tracking components."""
    
    @abstractmethod
    def update_tracks(self, detections: List[DetectionResult]) -> List[DetectionResult]:
        """Update vehicle tracks with new detections."""
        pass
    
    @abstractmethod
    def get_track_history(self, track_id: int) -> List[DetectionResult]:
        """Get history for a specific track."""
        pass
    
    @abstractmethod
    def reset_tracks(self) -> None:
        """Reset all tracks."""
        pass


class IStorageManager(ABC):
    """Interface for storage management components."""
    
    @abstractmethod
    def save_violation(self, violation: ViolationEvent) -> bool:
        """Save a violation event."""
        pass
    
    @abstractmethod
    def get_violations(self, filters: Dict[str, Any]) -> List[ViolationEvent]:
        """Retrieve violations with filters."""
        pass
    
    @abstractmethod
    def save_snapshot(self, image: np.ndarray, violation_id: str) -> str:
        """Save violation snapshot and return path."""
        pass
    
    @abstractmethod
    def get_snapshot(self, snapshot_path: str) -> Optional[np.ndarray]:
        """Retrieve snapshot image."""
        pass