"""
Vehicle tracking service using DeepSORT.
"""
import logging
from typing import List, Dict, Optional, Tuple
import numpy as np
from collections import defaultdict, deque

try:
    from deep_sort_realtime import DeepSort
except ImportError:
    DeepSort = None
    logging.warning("DeepSORT not available. Install with: pip install deep-sort-realtime")

from src.interfaces.base_interfaces import IVehicleTracker
from src.models.data_models import DetectionResult


logger = logging.getLogger(__name__)


class VehicleTracker(IVehicleTracker):
    """DeepSORT-based vehicle tracker for associating violations with unique vehicle IDs."""
    
    def __init__(self, max_age: int = 30, n_init: int = 3, max_iou_distance: float = 0.7):
        """Initialize vehicle tracker.
        
        Args:
            max_age: Maximum number of frames to keep a track without detections
            n_init: Number of consecutive detections before track is confirmed
            max_iou_distance: Maximum IoU distance for track association
        """
        if DeepSort is None:
            raise ImportError("DeepSORT not available. Install with: pip install deep-sort-realtime")
        
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=max_iou_distance,
            embedder="mobilenet",  # Use MobileNet for feature extraction
            half=True,  # Use half precision for speed
            bgr=True,  # Input format is BGR
            embedder_gpu=True,  # Use GPU if available
            embedder_model_name=None,
            embedder_wts=None,
            polygon=False,
            today=None
        )
        
        self.track_history = defaultdict(lambda: deque(maxlen=100))  # Store last 100 detections per track
        self.track_trajectories = defaultdict(list)  # Store full trajectories
        self.active_tracks = set()
        self.frame_count = 0
        
        logger.info("VehicleTracker initialized with DeepSORT")
    
    def update_tracks(self, detections: List[DetectionResult]) -> List[DetectionResult]:
        """Update vehicle tracks with new detections.
        
        Args:
            detections: List of detection results
            
        Returns:
            List of detection results with track IDs assigned
        """
        if not detections:
            # Update tracker with empty detections to age out old tracks
            self.tracker.update_tracks([], frame=np.zeros((480, 640, 3), dtype=np.uint8))
            self.frame_count += 1
            return []
        
        try:
            # Convert detections to DeepSORT format
            raw_detections = []
            for detection in detections:
                x1, y1, x2, y2 = detection.bbox
                confidence = detection.confidence
                class_name = detection.class_name
                
                # DeepSORT expects [x1, y1, x2, y2, confidence, class_name]
                raw_detections.append([x1, y1, x2, y2, confidence, class_name])
            
            # Create a dummy frame for DeepSORT (it needs frame for feature extraction)
            # In practice, you would pass the actual frame here
            dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Update tracks
            tracks = self.tracker.update_tracks(raw_detections, frame=dummy_frame)
            
            # Create updated detection results with track IDs
            tracked_detections = []
            current_active_tracks = set()
            
            for track in tracks:
                if not track.is_confirmed():
                    continue
                
                track_id = track.track_id
                current_active_tracks.add(track_id)
                
                # Find corresponding detection
                ltrb = track.to_ltrb()
                x1, y1, x2, y2 = map(int, ltrb)
                
                # Find best matching detection based on IoU
                best_detection = None
                best_iou = 0
                
                for detection in detections:
                    iou = self._calculate_iou(detection.bbox, (x1, y1, x2, y2))
                    if iou > best_iou:
                        best_iou = iou
                        best_detection = detection
                
                if best_detection and best_iou > 0.3:  # Minimum IoU threshold
                    # Create new detection with track ID
                    tracked_detection = DetectionResult(
                        bbox=(x1, y1, x2, y2),
                        confidence=best_detection.confidence,
                        class_id=best_detection.class_id,
                        class_name=best_detection.class_name,
                        timestamp=best_detection.timestamp,
                        frame_id=best_detection.frame_id,
                        track_id=track_id
                    )
                    
                    tracked_detections.append(tracked_detection)
                    
                    # Update track history
                    self.track_history[track_id].append(tracked_detection)
                    self.track_trajectories[track_id].append({
                        'bbox': (x1, y1, x2, y2),
                        'timestamp': best_detection.timestamp,
                        'frame_count': self.frame_count,
                        'confidence': best_detection.confidence
                    })
            
            # Update active tracks
            self.active_tracks = current_active_tracks
            self.frame_count += 1
            
            logger.debug(f"Updated {len(tracked_detections)} tracks, active tracks: {len(self.active_tracks)}")
            return tracked_detections
            
        except Exception as e:
            logger.error(f"Error updating tracks: {e}")
            # Return original detections without track IDs
            return detections
    
    def get_track_history(self, track_id: int) -> List[DetectionResult]:
        """Get history for a specific track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            List of detection results for the track
        """
        return list(self.track_history.get(track_id, []))
    
    def get_track_trajectory(self, track_id: int) -> List[Dict]:
        """Get trajectory for a specific track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            List of trajectory points with bbox, timestamp, and metadata
        """
        return self.track_trajectories.get(track_id, [])
    
    def get_track_velocity(self, track_id: int, window_size: int = 5) -> Optional[Tuple[float, float]]:
        """Calculate track velocity over recent frames.
        
        Args:
            track_id: Track identifier
            window_size: Number of recent frames to consider
            
        Returns:
            Velocity as (vx, vy) in pixels per frame, or None if insufficient data
        """
        trajectory = self.track_trajectories.get(track_id, [])
        if len(trajectory) < 2:
            return None
        
        # Use recent trajectory points
        recent_points = trajectory[-window_size:]
        if len(recent_points) < 2:
            return None
        
        # Calculate velocity using linear regression or simple difference
        start_point = recent_points[0]
        end_point = recent_points[-1]
        
        # Get center points of bounding boxes
        start_center = self._get_bbox_center(start_point['bbox'])
        end_center = self._get_bbox_center(end_point['bbox'])
        
        # Calculate time difference
        time_diff = end_point['frame_count'] - start_point['frame_count']
        if time_diff == 0:
            return None
        
        # Calculate velocity
        vx = (end_center[0] - start_center[0]) / time_diff
        vy = (end_center[1] - start_center[1]) / time_diff
        
        return (vx, vy)
    
    def get_track_direction(self, track_id: int) -> Optional[str]:
        """Get general direction of track movement.
        
        Args:
            track_id: Track identifier
            
        Returns:
            Direction as string ('north', 'south', 'east', 'west', 'northeast', etc.)
        """
        velocity = self.get_track_velocity(track_id)
        if velocity is None:
            return None
        
        vx, vy = velocity
        
        # Determine primary direction
        if abs(vx) > abs(vy):
            # Horizontal movement dominant
            if vx > 0:
                primary = 'east'
            else:
                primary = 'west'
            
            # Add secondary direction if significant
            if abs(vy) > abs(vx) * 0.5:  # Secondary direction is at least 50% of primary
                if vy < 0:
                    return f"north{primary}"
                else:
                    return f"south{primary}"
            else:
                return primary
        else:
            # Vertical movement dominant
            if vy < 0:
                primary = 'north'
            else:
                primary = 'south'
            
            # Add secondary direction if significant
            if abs(vx) > abs(vy) * 0.5:
                if vx > 0:
                    return f"{primary}east"
                else:
                    return f"{primary}west"
            else:
                return primary
    
    def reset_tracks(self) -> None:
        """Reset all tracks."""
        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            max_iou_distance=0.7,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=True
        )
        
        self.track_history.clear()
        self.track_trajectories.clear()
        self.active_tracks.clear()
        self.frame_count = 0
        
        logger.info("All tracks reset")
    
    def get_active_tracks(self) -> List[int]:
        """Get list of currently active track IDs.
        
        Returns:
            List of active track IDs
        """
        return list(self.active_tracks)
    
    def get_track_stats(self) -> Dict:
        """Get tracking statistics.
        
        Returns:
            Dictionary with tracking statistics
        """
        total_tracks = len(self.track_history)
        active_tracks = len(self.active_tracks)
        
        # Calculate average track length
        if total_tracks > 0:
            avg_track_length = sum(len(history) for history in self.track_history.values()) / total_tracks
        else:
            avg_track_length = 0
        
        return {
            "total_tracks": total_tracks,
            "active_tracks": active_tracks,
            "average_track_length": avg_track_length,
            "frame_count": self.frame_count
        }
    
    def _calculate_iou(self, bbox1: Tuple[int, int, int, int], 
                      bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate Intersection over Union (IoU) between two bounding boxes.
        
        Args:
            bbox1: First bounding box as (x1, y1, x2, y2)
            bbox2: Second bounding box as (x1, y1, x2, y2)
            
        Returns:
            IoU value between 0 and 1
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection area
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - intersection_area
        
        if union_area == 0:
            return 0.0
        
        return intersection_area / union_area
    
    def _get_bbox_center(self, bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """Get center point of bounding box.
        
        Args:
            bbox: Bounding box as (x1, y1, x2, y2)
            
        Returns:
            Center point as (cx, cy)
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        return (cx, cy)