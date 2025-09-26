"""
Violation snapshot capture service for saving violation images with metadata.
"""
import os
import logging
from typing import Optional, Tuple, Dict, Any, List
from datetime import datetime
import cv2
import numpy as np
import json

from src.models.data_models import ViolationEvent, DetectionResult
from config.settings import settings


logger = logging.getLogger(__name__)


class SnapshotCaptureService:
    """Service for capturing and managing violation snapshots."""
    
    def __init__(self, snapshots_dir: str = None):
        """Initialize snapshot capture service.
        
        Args:
            snapshots_dir: Directory to save snapshots
        """
        self.snapshots_dir = snapshots_dir or settings.SNAPSHOTS_DIR
        os.makedirs(self.snapshots_dir, exist_ok=True)
        
        # Snapshot configuration
        self.crop_margin = 50  # Pixels to add around vehicle bbox
        self.overlay_info = True  # Whether to overlay violation info
        self.save_metadata = True  # Whether to save metadata JSON
        self.image_quality = 95  # JPEG quality (0-100)
        
        logger.info(f"SnapshotCaptureService initialized with directory: {self.snapshots_dir}")
    
    def capture_violation_snapshot(self, violation: ViolationEvent, frame: np.ndarray,
                                 full_frame: bool = False) -> str:
        """Capture snapshot for a violation event.
        
        Args:
            violation: Violation event
            frame: Current frame
            full_frame: Whether to save full frame or cropped around vehicle
            
        Returns:
            Path to saved snapshot
        """
        try:
            # Generate filename
            timestamp = violation.timestamp.strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"{violation.violation_type}_{violation.violation_id}_{timestamp}.jpg"
            snapshot_path = os.path.join(self.snapshots_dir, filename)
            
            # Prepare image
            if full_frame:
                snapshot_image = frame.copy()
            else:
                snapshot_image = self._crop_around_vehicle(frame, violation.vehicle_detection)
            
            # Add overlay information
            if self.overlay_info:
                snapshot_image = self._add_violation_overlay(snapshot_image, violation, full_frame)
            
            # Save image
            cv2.imwrite(snapshot_path, snapshot_image, 
                       [cv2.IMWRITE_JPEG_QUALITY, self.image_quality])
            
            # Save metadata if enabled
            if self.save_metadata:
                self._save_snapshot_metadata(violation, snapshot_path, frame.shape)
            
            # Update violation with snapshot path
            violation.snapshot_path = snapshot_path
            
            logger.info(f"Captured violation snapshot: {filename}")
            return snapshot_path
            
        except Exception as e:
            logger.error(f"Error capturing violation snapshot: {e}")
            return ""
    
    def _crop_around_vehicle(self, frame: np.ndarray, detection: DetectionResult) -> np.ndarray:
        """Crop frame around detected vehicle with margin.
        
        Args:
            frame: Full frame
            detection: Vehicle detection
            
        Returns:
            Cropped image around vehicle
        """
        x1, y1, x2, y2 = detection.bbox
        height, width = frame.shape[:2]
        
        # Add margin around bounding box
        crop_x1 = max(0, x1 - self.crop_margin)
        crop_y1 = max(0, y1 - self.crop_margin)
        crop_x2 = min(width, x2 + self.crop_margin)
        crop_y2 = min(height, y2 + self.crop_margin)
        
        return frame[crop_y1:crop_y2, crop_x1:crop_x2]
    
    def _add_violation_overlay(self, image: np.ndarray, violation: ViolationEvent,
                              full_frame: bool = False) -> np.ndarray:
        """Add violation information overlay to image.
        
        Args:
            image: Image to overlay on
            violation: Violation event
            full_frame: Whether this is a full frame or cropped image
            
        Returns:
            Image with overlay
        """
        overlay_image = image.copy()
        
        # Prepare overlay text
        overlay_lines = [
            f"VIOLATION: {violation.violation_type.upper()}",
            f"Time: {violation.timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Vehicle: {violation.vehicle_detection.class_name}",
            f"Confidence: {violation.confidence:.2f}",
            f"Camera: {violation.camera_id}"
        ]
        
        if violation.track_id:
            overlay_lines.append(f"Track ID: {violation.track_id}")
        
        # Overlay configuration
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        line_height = 25
        margin = 10
        
        # Calculate overlay background size
        max_width = 0
        for line in overlay_lines:
            (text_width, text_height), _ = cv2.getTextSize(line, font, font_scale, font_thickness)
            max_width = max(max_width, text_width)
        
        overlay_height = len(overlay_lines) * line_height + 2 * margin
        overlay_width = max_width + 2 * margin
        
        # Create semi-transparent overlay background
        overlay_bg = np.zeros((overlay_height, overlay_width, 3), dtype=np.uint8)
        overlay_bg[:] = (0, 0, 0)  # Black background
        
        # Add text to overlay
        for i, line in enumerate(overlay_lines):
            y_pos = margin + (i + 1) * line_height
            cv2.putText(overlay_bg, line, (margin, y_pos), font, font_scale, 
                       (255, 255, 255), font_thickness)
        
        # Position overlay on image
        img_height, img_width = overlay_image.shape[:2]
        
        # Place overlay at top-left corner
        overlay_x = 10
        overlay_y = 10
        
        # Ensure overlay fits in image
        if overlay_y + overlay_height > img_height:
            overlay_y = img_height - overlay_height - 10
        if overlay_x + overlay_width > img_width:
            overlay_x = img_width - overlay_width - 10
        
        # Blend overlay with image
        roi = overlay_image[overlay_y:overlay_y + overlay_height, 
                           overlay_x:overlay_x + overlay_width]
        
        if roi.shape[:2] == overlay_bg.shape[:2]:
            # Alpha blending for semi-transparency
            alpha = 0.8
            blended = cv2.addWeighted(roi, 1 - alpha, overlay_bg, alpha, 0)
            overlay_image[overlay_y:overlay_y + overlay_height, 
                         overlay_x:overlay_x + overlay_width] = blended
        
        # Highlight vehicle bounding box if full frame
        if full_frame:
            x1, y1, x2, y2 = violation.vehicle_detection.bbox
            cv2.rectangle(overlay_image, (x1, y1), (x2, y2), (0, 0, 255), 3)
            
            # Add arrow pointing to vehicle
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            cv2.arrowedLine(overlay_image, (center_x, center_y - 50), 
                           (center_x, center_y - 10), (0, 0, 255), 3)
        
        return overlay_image
    
    def _save_snapshot_metadata(self, violation: ViolationEvent, snapshot_path: str,
                               frame_shape: Tuple[int, int, int]) -> None:
        """Save metadata for snapshot.
        
        Args:
            violation: Violation event
            snapshot_path: Path to snapshot image
            frame_shape: Shape of original frame
        """
        try:
            metadata = {
                "violation_id": violation.violation_id,
                "violation_type": violation.violation_type,
                "timestamp": violation.timestamp.isoformat(),
                "camera_id": violation.camera_id,
                "snapshot_path": snapshot_path,
                "vehicle_detection": {
                    "bbox": violation.vehicle_detection.bbox,
                    "confidence": violation.vehicle_detection.confidence,
                    "class_id": violation.vehicle_detection.class_id,
                    "class_name": violation.vehicle_detection.class_name,
                    "track_id": violation.track_id
                },
                "frame_info": {
                    "height": frame_shape[0],
                    "width": frame_shape[1],
                    "channels": frame_shape[2] if len(frame_shape) > 2 else 1
                },
                "capture_settings": {
                    "crop_margin": self.crop_margin,
                    "image_quality": self.image_quality,
                    "overlay_info": self.overlay_info
                }
            }
            
            # Save metadata as JSON
            metadata_path = snapshot_path.replace('.jpg', '_metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.debug(f"Saved snapshot metadata: {metadata_path}")
            
        except Exception as e:
            logger.error(f"Error saving snapshot metadata: {e}")
    
    def load_snapshot_metadata(self, snapshot_path: str) -> Optional[Dict[str, Any]]:
        """Load metadata for a snapshot.
        
        Args:
            snapshot_path: Path to snapshot image
            
        Returns:
            Metadata dictionary or None if not found
        """
        try:
            metadata_path = snapshot_path.replace('.jpg', '_metadata.json')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"Error loading snapshot metadata: {e}")
        
        return None
    
    def get_snapshot_list(self, violation_type: str = None, 
                         start_date: datetime = None, 
                         end_date: datetime = None) -> List[Dict[str, Any]]:
        """Get list of snapshots with optional filtering.
        
        Args:
            violation_type: Filter by violation type
            start_date: Filter by start date
            end_date: Filter by end date
            
        Returns:
            List of snapshot information
        """
        snapshots = []
        
        try:
            for filename in os.listdir(self.snapshots_dir):
                if not filename.endswith('.jpg'):
                    continue
                
                snapshot_path = os.path.join(self.snapshots_dir, filename)
                metadata = self.load_snapshot_metadata(snapshot_path)
                
                if metadata:
                    # Apply filters
                    if violation_type and metadata.get('violation_type') != violation_type:
                        continue
                    
                    snapshot_time = datetime.fromisoformat(metadata.get('timestamp', ''))
                    if start_date and snapshot_time < start_date:
                        continue
                    if end_date and snapshot_time > end_date:
                        continue
                    
                    snapshots.append({
                        'filename': filename,
                        'path': snapshot_path,
                        'metadata': metadata
                    })
            
            # Sort by timestamp (newest first)
            snapshots.sort(key=lambda x: x['metadata'].get('timestamp', ''), reverse=True)
            
        except Exception as e:
            logger.error(f"Error getting snapshot list: {e}")
        
        return snapshots
    
    def cleanup_old_snapshots(self, max_age_days: int = 30) -> int:
        """Clean up old snapshots.
        
        Args:
            max_age_days: Maximum age of snapshots to keep
            
        Returns:
            Number of snapshots cleaned up
        """
        cleaned_count = 0
        cutoff_date = datetime.now().timestamp() - (max_age_days * 24 * 3600)
        
        try:
            for filename in os.listdir(self.snapshots_dir):
                file_path = os.path.join(self.snapshots_dir, filename)
                
                # Check file age
                if os.path.getmtime(file_path) < cutoff_date:
                    try:
                        os.remove(file_path)
                        cleaned_count += 1
                        
                        # Also remove metadata file if it exists
                        if filename.endswith('.jpg'):
                            metadata_path = file_path.replace('.jpg', '_metadata.json')
                            if os.path.exists(metadata_path):
                                os.remove(metadata_path)
                        
                    except Exception as e:
                        logger.error(f"Error removing old snapshot {filename}: {e}")
            
            logger.info(f"Cleaned up {cleaned_count} old snapshots")
            
        except Exception as e:
            logger.error(f"Error during snapshot cleanup: {e}")
        
        return cleaned_count
    
    def get_storage_stats(self) -> Dict[str, Any]:
        """Get storage statistics for snapshots.
        
        Returns:
            Dictionary with storage statistics
        """
        stats = {
            "total_snapshots": 0,
            "total_size_mb": 0,
            "violation_types": {},
            "oldest_snapshot": None,
            "newest_snapshot": None
        }
        
        try:
            total_size = 0
            oldest_time = None
            newest_time = None
            
            for filename in os.listdir(self.snapshots_dir):
                if not filename.endswith('.jpg'):
                    continue
                
                file_path = os.path.join(self.snapshots_dir, filename)
                file_size = os.path.getsize(file_path)
                total_size += file_size
                stats["total_snapshots"] += 1
                
                # Get file modification time
                file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                if oldest_time is None or file_time < oldest_time:
                    oldest_time = file_time
                if newest_time is None or file_time > newest_time:
                    newest_time = file_time
                
                # Count by violation type (from filename)
                if '_' in filename:
                    violation_type = filename.split('_')[0]
                    stats["violation_types"][violation_type] = \
                        stats["violation_types"].get(violation_type, 0) + 1
            
            stats["total_size_mb"] = total_size / (1024 * 1024)
            stats["oldest_snapshot"] = oldest_time.isoformat() if oldest_time else None
            stats["newest_snapshot"] = newest_time.isoformat() if newest_time else None
            
        except Exception as e:
            logger.error(f"Error getting storage stats: {e}")
        
        return stats