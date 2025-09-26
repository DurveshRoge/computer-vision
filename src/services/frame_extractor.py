"""
Frame extraction and management services.
"""
import os
import logging
import hashlib
from datetime import datetime
from typing import Optional, List, Dict, Any
import cv2
import numpy as np

from config.settings import settings


logger = logging.getLogger(__name__)


class FrameExtractor:
    """Extracts and manages video frames with timestamp tracking and indexing."""
    
    def __init__(self, cache_dir: str = "./data/frame_cache"):
        """Initialize frame extractor.
        
        Args:
            cache_dir: Directory to cache extracted frames
        """
        self.cache_dir = cache_dir
        self.frame_index = {}  # Maps frame_id to metadata
        self.current_video_id = None
        self.frame_counter = 0
        
        os.makedirs(cache_dir, exist_ok=True)
    
    def extract_frame(self, frame: np.ndarray, video_path: str, 
                     frame_number: int, timestamp: float) -> str:
        """Extract and index a frame.
        
        Args:
            frame: Frame as numpy array
            video_path: Source video path
            frame_number: Frame number in video
            timestamp: Timestamp in seconds
            
        Returns:
            Unique frame ID
        """
        try:
            # Generate unique frame ID
            frame_id = self._generate_frame_id(video_path, frame_number, timestamp)
            
            # Create frame metadata
            metadata = {
                "frame_id": frame_id,
                "video_path": video_path,
                "frame_number": frame_number,
                "timestamp": timestamp,
                "extraction_time": datetime.now(),
                "frame_shape": frame.shape,
                "frame_hash": self._compute_frame_hash(frame),
                "cached": False,
                "cache_path": None
            }
            
            # Validate frame quality
            quality_info = self._validate_frame_quality(frame)
            metadata.update(quality_info)
            
            # Store in index
            self.frame_index[frame_id] = metadata
            
            logger.debug(f"Extracted frame {frame_id} from {video_path}")
            return frame_id
            
        except Exception as e:
            logger.error(f"Error extracting frame: {e}")
            return None
    
    def cache_frame(self, frame_id: str, frame: np.ndarray) -> bool:
        """Cache a frame to disk.
        
        Args:
            frame_id: Frame identifier
            frame: Frame to cache
            
        Returns:
            True if caching successful, False otherwise
        """
        if frame_id not in self.frame_index:
            logger.error(f"Frame ID {frame_id} not found in index")
            return False
        
        try:
            cache_path = os.path.join(self.cache_dir, f"{frame_id}.jpg")
            
            # Save frame as JPEG
            success = cv2.imwrite(cache_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            if success:
                # Update metadata
                self.frame_index[frame_id]["cached"] = True
                self.frame_index[frame_id]["cache_path"] = cache_path
                logger.debug(f"Cached frame {frame_id} to {cache_path}")
                return True
            else:
                logger.error(f"Failed to save frame {frame_id}")
                return False
                
        except Exception as e:
            logger.error(f"Error caching frame {frame_id}: {e}")
            return False
    
    def get_cached_frame(self, frame_id: str) -> Optional[np.ndarray]:
        """Retrieve cached frame.
        
        Args:
            frame_id: Frame identifier
            
        Returns:
            Frame as numpy array or None if not found
        """
        if frame_id not in self.frame_index:
            logger.error(f"Frame ID {frame_id} not found in index")
            return None
        
        metadata = self.frame_index[frame_id]
        if not metadata["cached"]:
            logger.warning(f"Frame {frame_id} is not cached")
            return None
        
        try:
            cache_path = metadata["cache_path"]
            if not os.path.exists(cache_path):
                logger.error(f"Cached frame file not found: {cache_path}")
                # Update metadata
                self.frame_index[frame_id]["cached"] = False
                self.frame_index[frame_id]["cache_path"] = None
                return None
            
            frame = cv2.imread(cache_path)
            return frame
            
        except Exception as e:
            logger.error(f"Error loading cached frame {frame_id}: {e}")
            return None
    
    def get_frame_metadata(self, frame_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a frame.
        
        Args:
            frame_id: Frame identifier
            
        Returns:
            Frame metadata dictionary or None if not found
        """
        return self.frame_index.get(frame_id)
    
    def get_frames_by_video(self, video_path: str) -> List[str]:
        """Get all frame IDs for a specific video.
        
        Args:
            video_path: Video file path
            
        Returns:
            List of frame IDs
        """
        return [
            frame_id for frame_id, metadata in self.frame_index.items()
            if metadata["video_path"] == video_path
        ]
    
    def get_frames_by_timerange(self, video_path: str, start_time: float, 
                               end_time: float) -> List[str]:
        """Get frame IDs within a time range.
        
        Args:
            video_path: Video file path
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            List of frame IDs within the time range
        """
        return [
            frame_id for frame_id, metadata in self.frame_index.items()
            if (metadata["video_path"] == video_path and 
                start_time <= metadata["timestamp"] <= end_time)
        ]
    
    def cleanup_cache(self, max_age_hours: int = 24) -> int:
        """Clean up old cached frames.
        
        Args:
            max_age_hours: Maximum age of cached frames in hours
            
        Returns:
            Number of frames cleaned up
        """
        cleaned_count = 0
        current_time = datetime.now()
        
        for frame_id, metadata in list(self.frame_index.items()):
            if not metadata["cached"]:
                continue
            
            extraction_time = metadata["extraction_time"]
            age_hours = (current_time - extraction_time).total_seconds() / 3600
            
            if age_hours > max_age_hours:
                try:
                    cache_path = metadata["cache_path"]
                    if cache_path and os.path.exists(cache_path):
                        os.remove(cache_path)
                    
                    # Remove from index
                    del self.frame_index[frame_id]
                    cleaned_count += 1
                    
                except Exception as e:
                    logger.error(f"Error cleaning up frame {frame_id}: {e}")
        
        logger.info(f"Cleaned up {cleaned_count} cached frames")
        return cleaned_count
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        total_frames = len(self.frame_index)
        cached_frames = sum(1 for metadata in self.frame_index.values() if metadata["cached"])
        
        # Calculate cache size
        cache_size_bytes = 0
        for metadata in self.frame_index.values():
            if metadata["cached"] and metadata["cache_path"]:
                try:
                    cache_size_bytes += os.path.getsize(metadata["cache_path"])
                except OSError:
                    pass
        
        return {
            "total_frames": total_frames,
            "cached_frames": cached_frames,
            "cache_hit_rate": cached_frames / total_frames if total_frames > 0 else 0,
            "cache_size_mb": cache_size_bytes / (1024 * 1024),
            "cache_directory": self.cache_dir
        }
    
    def _generate_frame_id(self, video_path: str, frame_number: int, timestamp: float) -> str:
        """Generate unique frame ID.
        
        Args:
            video_path: Source video path
            frame_number: Frame number
            timestamp: Timestamp
            
        Returns:
            Unique frame ID
        """
        # Create hash from video path, frame number, and timestamp
        content = f"{video_path}_{frame_number}_{timestamp:.3f}"
        frame_hash = hashlib.md5(content.encode()).hexdigest()[:12]
        
        # Format: video_name_frame_number_hash
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        return f"{video_name}_{frame_number:06d}_{frame_hash}"
    
    def _compute_frame_hash(self, frame: np.ndarray) -> str:
        """Compute hash of frame content.
        
        Args:
            frame: Frame as numpy array
            
        Returns:
            Frame content hash
        """
        # Convert frame to bytes and compute hash
        frame_bytes = frame.tobytes()
        return hashlib.md5(frame_bytes).hexdigest()
    
    def _validate_frame_quality(self, frame: np.ndarray) -> Dict[str, Any]:
        """Validate frame quality and detect issues.
        
        Args:
            frame: Frame to validate
            
        Returns:
            Dictionary with quality information
        """
        quality_info = {
            "is_valid": True,
            "issues": [],
            "brightness": 0.0,
            "contrast": 0.0,
            "blur_score": 0.0
        }
        
        try:
            # Check if frame is empty or corrupted
            if frame is None or frame.size == 0:
                quality_info["is_valid"] = False
                quality_info["issues"].append("empty_frame")
                return quality_info
            
            # Convert to grayscale for analysis
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
            
            # Calculate brightness (mean pixel value)
            brightness = np.mean(gray)
            quality_info["brightness"] = float(brightness)
            
            # Calculate contrast (standard deviation)
            contrast = np.std(gray)
            quality_info["contrast"] = float(contrast)
            
            # Calculate blur score using Laplacian variance
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            quality_info["blur_score"] = float(blur_score)
            
            # Check for quality issues
            if brightness < 30:
                quality_info["issues"].append("too_dark")
            elif brightness > 225:
                quality_info["issues"].append("too_bright")
            
            if contrast < 20:
                quality_info["issues"].append("low_contrast")
            
            if blur_score < 100:
                quality_info["issues"].append("blurry")
            
        except Exception as e:
            logger.error(f"Error validating frame quality: {e}")
            quality_info["is_valid"] = False
            quality_info["issues"].append("validation_error")
        
        return quality_info