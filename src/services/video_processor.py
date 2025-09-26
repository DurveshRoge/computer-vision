"""
Video processing services for traffic violation detection.
"""
import os
import logging
from typing import Optional, Generator, Tuple
import cv2
import numpy as np

from src.interfaces.base_interfaces import IVideoProcessor
from config.settings import settings


logger = logging.getLogger(__name__)


class VideoFileProcessor(IVideoProcessor):
    """Processes video files for traffic violation detection."""
    
    def __init__(self, target_fps: int = None, target_size: Tuple[int, int] = None):
        """Initialize video file processor.
        
        Args:
            target_fps: Target FPS for processing (None to use original)
            target_size: Target frame size as (width, height) (None to use original)
        """
        self.target_fps = target_fps or settings.TARGET_FPS
        self.target_size = target_size or (settings.FRAME_WIDTH, settings.FRAME_HEIGHT)
        self.cap: Optional[cv2.VideoCapture] = None
        self.current_file: Optional[str] = None
        self.frame_count = 0
        self.total_frames = 0
        self.original_fps = 0
        self.frame_skip = 1
        
    def connect_stream(self, stream_url: str) -> bool:
        """Connect to video file.
        
        Args:
            stream_url: Path to video file
            
        Returns:
            True if connection successful, False otherwise
        """
        try:
            if not os.path.exists(stream_url):
                logger.error(f"Video file not found: {stream_url}")
                return False
            
            self.cap = cv2.VideoCapture(stream_url)
            if not self.cap.isOpened():
                logger.error(f"Failed to open video file: {stream_url}")
                return False
            
            self.current_file = stream_url
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.original_fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.frame_count = 0
            
            # Calculate frame skip for target FPS
            if self.target_fps and self.original_fps > self.target_fps:
                self.frame_skip = int(self.original_fps / self.target_fps)
            else:
                self.frame_skip = 1
            
            logger.info(f"Connected to video: {stream_url}")
            logger.info(f"Total frames: {self.total_frames}, Original FPS: {self.original_fps}")
            logger.info(f"Target FPS: {self.target_fps}, Frame skip: {self.frame_skip}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error connecting to video file: {e}")
            return False
    
    def get_next_frame(self) -> Optional[np.ndarray]:
        """Get next frame from video.
        
        Returns:
            Frame as numpy array or None if no more frames
        """
        if self.cap is None or not self.cap.isOpened():
            return None
        
        try:
            # Skip frames to achieve target FPS
            for _ in range(self.frame_skip):
                ret, frame = self.cap.read()
                if not ret:
                    return None
                self.frame_count += 1
            
            if frame is not None:
                # Preprocess frame
                frame = self.preprocess_frame(frame)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error reading frame: {e}")
            return None
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame for analysis.
        
        Args:
            frame: Input frame
            
        Returns:
            Preprocessed frame
        """
        try:
            # Resize frame if target size specified
            if self.target_size:
                current_height, current_width = frame.shape[:2]
                target_width, target_height = self.target_size
                
                if (current_width, current_height) != (target_width, target_height):
                    frame = cv2.resize(frame, (target_width, target_height))
            
            # Ensure frame is in BGR format (OpenCV default)
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                # Already BGR, no conversion needed
                pass
            elif len(frame.shape) == 3 and frame.shape[2] == 4:
                # BGRA to BGR
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            elif len(frame.shape) == 2:
                # Grayscale to BGR
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error preprocessing frame: {e}")
            return frame
    
    def disconnect_stream(self) -> None:
        """Disconnect from video stream."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        logger.info(f"Disconnected from video: {self.current_file}")
        self.current_file = None
        self.frame_count = 0
        self.total_frames = 0
    
    def get_progress(self) -> float:
        """Get processing progress as percentage.
        
        Returns:
            Progress percentage (0.0 to 100.0)
        """
        if self.total_frames == 0:
            return 0.0
        return (self.frame_count / self.total_frames) * 100.0
    
    def get_video_info(self) -> dict:
        """Get video information.
        
        Returns:
            Dictionary with video information
        """
        if self.cap is None:
            return {"status": "not_connected"}
        
        return {
            "status": "connected",
            "file_path": self.current_file,
            "total_frames": self.total_frames,
            "current_frame": self.frame_count,
            "original_fps": self.original_fps,
            "target_fps": self.target_fps,
            "frame_skip": self.frame_skip,
            "progress_percent": self.get_progress()
        }
    
    def seek_to_frame(self, frame_number: int) -> bool:
        """Seek to specific frame.
        
        Args:
            frame_number: Frame number to seek to
            
        Returns:
            True if seek successful, False otherwise
        """
        if self.cap is None or not self.cap.isOpened():
            return False
        
        try:
            if 0 <= frame_number < self.total_frames:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                self.frame_count = frame_number
                return True
            else:
                logger.warning(f"Frame number {frame_number} out of range [0, {self.total_frames})")
                return False
                
        except Exception as e:
            logger.error(f"Error seeking to frame {frame_number}: {e}")
            return False


class BatchProcessor:
    """Processes video files in batch mode for offline analysis."""
    
    def __init__(self, output_dir: str = "./data/batch_results"):
        """Initialize batch processor.
        
        Args:
            output_dir: Directory to save batch processing results
        """
        self.output_dir = output_dir
        self.video_processor = VideoFileProcessor()
        os.makedirs(output_dir, exist_ok=True)
    
    def process_video_file(self, video_path: str) -> Generator[Tuple[np.ndarray, dict], None, None]:
        """Process a single video file.
        
        Args:
            video_path: Path to video file
            
        Yields:
            Tuple of (frame, metadata) for each processed frame
        """
        if not self.video_processor.connect_stream(video_path):
            logger.error(f"Failed to connect to video: {video_path}")
            return
        
        try:
            frame_index = 0
            while True:
                frame = self.video_processor.get_next_frame()
                if frame is None:
                    break
                
                metadata = {
                    "frame_index": frame_index,
                    "video_path": video_path,
                    "timestamp": frame_index / self.video_processor.target_fps,
                    "progress": self.video_processor.get_progress()
                }
                
                yield frame, metadata
                frame_index += 1
                
        finally:
            self.video_processor.disconnect_stream()
    
    def process_video_batch(self, video_paths: list) -> Generator[Tuple[str, np.ndarray, dict], None, None]:
        """Process multiple video files in batch.
        
        Args:
            video_paths: List of video file paths
            
        Yields:
            Tuple of (video_path, frame, metadata) for each processed frame
        """
        for video_path in video_paths:
            logger.info(f"Processing video: {video_path}")
            
            for frame, metadata in self.process_video_file(video_path):
                yield video_path, frame, metadata
    
    def validate_video_file(self, video_path: str) -> dict:
        """Validate video file and return information.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with validation results and video info
        """
        result = {
            "valid": False,
            "error": None,
            "info": {}
        }
        
        try:
            if not os.path.exists(video_path):
                result["error"] = "File not found"
                return result
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                result["error"] = "Cannot open video file"
                return result
            
            # Get video information
            result["info"] = {
                "path": video_path,
                "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "fps": cap.get(cv2.CAP_PROP_FPS),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "duration_seconds": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
            }
            
            cap.release()
            result["valid"] = True
            
        except Exception as e:
            result["error"] = str(e)
        
        return result