"""
Detection pipeline that integrates YOLOv8 detection with DeepSORT tracking.
"""
import logging
from typing import List, Optional, Dict, Any
import numpy as np

from src.detection.yolo_detector import YOLOv8Detector
from src.services.vehicle_tracker import VehicleTracker
from src.models.data_models import DetectionResult
from config.settings import settings


logger = logging.getLogger(__name__)


class DetectionTrackingPipeline:
    """Integrated pipeline for vehicle detection and tracking."""
    
    def __init__(self, model_path: str = None, confidence_threshold: float = None):
        """Initialize detection and tracking pipeline.
        
        Args:
            model_path: Path to YOLOv8 model
            confidence_threshold: Detection confidence threshold
        """
        self.model_path = model_path or settings.YOLO_MODEL_PATH
        self.confidence_threshold = confidence_threshold or settings.CONFIDENCE_THRESHOLD
        
        # Initialize detector
        self.detector = YOLOv8Detector(
            model_path=self.model_path,
            confidence_threshold=self.confidence_threshold
        )
        
        # Initialize tracker
        try:
            self.tracker = VehicleTracker(
                max_age=30,  # Keep tracks for 30 frames without detection
                n_init=3,    # Require 3 consecutive detections to confirm track
                max_iou_distance=0.7  # Maximum IoU distance for association
            )
            self.tracking_enabled = True
        except ImportError:
            logger.warning("DeepSORT not available. Running without tracking.")
            self.tracker = None
            self.tracking_enabled = False
        
        self.frame_count = 0
        self.detection_stats = {
            "total_detections": 0,
            "tracked_detections": 0,
            "frames_processed": 0
        }
        
        logger.info(f"Detection pipeline initialized (tracking: {self.tracking_enabled})")
    
    def process_frame(self, frame: np.ndarray, frame_id: str = None) -> List[DetectionResult]:
        """Process a single frame through detection and tracking pipeline.
        
        Args:
            frame: Input frame as numpy array
            frame_id: Optional frame identifier
            
        Returns:
            List of detection results with track IDs (if tracking enabled)
        """
        if frame is None or frame.size == 0:
            logger.warning("Empty frame provided to pipeline")
            return []
        
        try:
            # Step 1: Vehicle Detection
            detections = self.detector.detect_vehicles(frame)
            
            if not detections:
                # No detections, but still update tracker to age out old tracks
                if self.tracking_enabled:
                    self.tracker.update_tracks([])
                self.frame_count += 1
                self.detection_stats["frames_processed"] += 1
                return []
            
            # Update frame_id if not provided
            if frame_id is None:
                frame_id = f"frame_{self.frame_count:06d}"
            
            # Update frame_id in detections
            for detection in detections:
                detection.frame_id = frame_id
            
            # Step 2: Vehicle Tracking (if enabled)
            if self.tracking_enabled:
                tracked_detections = self.tracker.update_tracks(detections)
                self.detection_stats["tracked_detections"] += len(tracked_detections)
                final_detections = tracked_detections
            else:
                final_detections = detections
            
            # Update statistics
            self.detection_stats["total_detections"] += len(detections)
            self.detection_stats["frames_processed"] += 1
            self.frame_count += 1
            
            logger.debug(f"Processed frame {frame_id}: {len(final_detections)} detections")
            return final_detections
            
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            return []
    
    def process_frame_batch(self, frames: List[np.ndarray], 
                           frame_ids: List[str] = None) -> List[List[DetectionResult]]:
        """Process multiple frames in batch.
        
        Args:
            frames: List of frames to process
            frame_ids: Optional list of frame identifiers
            
        Returns:
            List of detection results for each frame
        """
        if not frames:
            return []
        
        if frame_ids is None:
            frame_ids = [f"frame_{i:06d}" for i in range(len(frames))]
        
        results = []
        for i, frame in enumerate(frames):
            frame_id = frame_ids[i] if i < len(frame_ids) else f"frame_{i:06d}"
            detections = self.process_frame(frame, frame_id)
            results.append(detections)
        
        return results
    
    def get_track_info(self, track_id: int) -> Optional[Dict[str, Any]]:
        """Get information about a specific track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            Dictionary with track information or None if tracking disabled
        """
        if not self.tracking_enabled:
            return None
        
        history = self.tracker.get_track_history(track_id)
        trajectory = self.tracker.get_track_trajectory(track_id)
        velocity = self.tracker.get_track_velocity(track_id)
        direction = self.tracker.get_track_direction(track_id)
        
        if not history:
            return None
        
        # Calculate track statistics
        confidences = [det.confidence for det in history]
        avg_confidence = sum(confidences) / len(confidences)
        
        # Get vehicle class (most common class in track)
        classes = [det.class_name for det in history]
        most_common_class = max(set(classes), key=classes.count)
        
        return {
            "track_id": track_id,
            "vehicle_class": most_common_class,
            "track_length": len(history),
            "average_confidence": avg_confidence,
            "velocity": velocity,
            "direction": direction,
            "first_detection": history[0].timestamp,
            "last_detection": history[-1].timestamp,
            "trajectory_points": len(trajectory)
        }
    
    def get_active_tracks_info(self) -> List[Dict[str, Any]]:
        """Get information about all active tracks.
        
        Returns:
            List of track information dictionaries
        """
        if not self.tracking_enabled:
            return []
        
        active_tracks = self.tracker.get_active_tracks()
        return [self.get_track_info(track_id) for track_id in active_tracks 
                if self.get_track_info(track_id) is not None]
    
    def reset_pipeline(self) -> None:
        """Reset the detection and tracking pipeline."""
        if self.tracking_enabled:
            self.tracker.reset_tracks()
        
        self.frame_count = 0
        self.detection_stats = {
            "total_detections": 0,
            "tracked_detections": 0,
            "frames_processed": 0
        }
        
        logger.info("Detection pipeline reset")
    
    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics.
        
        Returns:
            Dictionary with pipeline statistics
        """
        stats = {
            "frames_processed": self.detection_stats["frames_processed"],
            "total_detections": self.detection_stats["total_detections"],
            "tracking_enabled": self.tracking_enabled,
            "model_info": self.detector.get_model_info()
        }
        
        if self.tracking_enabled:
            tracking_stats = self.tracker.get_track_stats()
            stats.update({
                "tracked_detections": self.detection_stats["tracked_detections"],
                "active_tracks": tracking_stats["active_tracks"],
                "total_tracks": tracking_stats["total_tracks"],
                "average_track_length": tracking_stats["average_track_length"]
            })
        
        # Calculate rates
        if stats["frames_processed"] > 0:
            stats["detections_per_frame"] = stats["total_detections"] / stats["frames_processed"]
            if self.tracking_enabled:
                stats["tracking_success_rate"] = (
                    stats["tracked_detections"] / stats["total_detections"] 
                    if stats["total_detections"] > 0 else 0
                )
        
        return stats
    
    def update_confidence_threshold(self, threshold: float) -> None:
        """Update detection confidence threshold.
        
        Args:
            threshold: New confidence threshold
        """
        self.detector.set_confidence_threshold(threshold)
        self.confidence_threshold = threshold
        logger.info(f"Updated confidence threshold to {threshold}")
    
    def visualize_detections_and_tracks(self, frame: np.ndarray, 
                                      detections: List[DetectionResult]) -> np.ndarray:
        """Visualize detections and tracks on frame.
        
        Args:
            frame: Input frame
            detections: Detection results to visualize
            
        Returns:
            Frame with visualizations
        """
        import cv2
        
        vis_frame = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            # Choose color based on whether detection has track ID
            if detection.track_id is not None:
                # Tracked detection - use green
                color = (0, 255, 0)
                label = f"ID:{detection.track_id} {detection.class_name}: {detection.confidence:.2f}"
            else:
                # Untracked detection - use blue
                color = (255, 0, 0)
                label = f"{detection.class_name}: {detection.confidence:.2f}"
            
            # Draw bounding box
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(vis_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(vis_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Draw track trajectory if available
            if detection.track_id is not None and self.tracking_enabled:
                trajectory = self.tracker.get_track_trajectory(detection.track_id)
                if len(trajectory) > 1:
                    # Draw trajectory line
                    points = []
                    for traj_point in trajectory[-10:]:  # Last 10 points
                        bbox = traj_point['bbox']
                        center_x = (bbox[0] + bbox[2]) // 2
                        center_y = (bbox[1] + bbox[3]) // 2
                        points.append((center_x, center_y))
                    
                    for i in range(1, len(points)):
                        cv2.line(vis_frame, points[i-1], points[i], color, 2)
        
        return vis_frame