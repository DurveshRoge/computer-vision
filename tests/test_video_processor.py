"""
Unit tests for video processing services.
"""
import unittest
import tempfile
import os
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.services.video_processor import VideoFileProcessor, BatchProcessor
from src.services.frame_extractor import FrameExtractor


class TestVideoFileProcessor(unittest.TestCase):
    """Test cases for VideoFileProcessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = VideoFileProcessor(target_fps=15, target_size=(640, 480))
    
    def test_initialization(self):
        """Test processor initialization."""
        self.assertEqual(self.processor.target_fps, 15)
        self.assertEqual(self.processor.target_size, (640, 480))
        self.assertIsNone(self.processor.cap)
    
    def test_connect_stream_file_not_found(self):
        """Test connection to non-existent file."""
        result = self.processor.connect_stream("nonexistent_file.mp4")
        self.assertFalse(result)
    
    @patch('cv2.VideoCapture')
    def test_connect_stream_success(self, mock_cv2_cap):
        """Test successful stream connection."""
        # Mock video capture
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            1: 1000,  # CAP_PROP_FRAME_COUNT
            5: 30.0   # CAP_PROP_FPS
        }.get(prop, 0)
        mock_cv2_cap.return_value = mock_cap
        
        # Mock file existence
        with patch('os.path.exists', return_value=True):
            result = self.processor.connect_stream("test_video.mp4")
        
        self.assertTrue(result)
        self.assertEqual(self.processor.total_frames, 1000)
        self.assertEqual(self.processor.original_fps, 30.0)
        self.assertEqual(self.processor.frame_skip, 2)  # 30/15 = 2
    
    def test_preprocess_frame(self):
        """Test frame preprocessing."""
        # Create test frame
        test_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        
        processed_frame = self.processor.preprocess_frame(test_frame)
        
        # Check if frame was resized to target size
        self.assertEqual(processed_frame.shape[:2], (480, 640))  # height, width
        self.assertEqual(processed_frame.shape[2], 3)  # BGR channels
    
    def test_get_progress(self):
        """Test progress calculation."""
        self.processor.total_frames = 100
        self.processor.frame_count = 25
        
        progress = self.processor.get_progress()
        self.assertEqual(progress, 25.0)
    
    def test_get_video_info_not_connected(self):
        """Test video info when not connected."""
        info = self.processor.get_video_info()
        self.assertEqual(info["status"], "not_connected")


class TestBatchProcessor(unittest.TestCase):
    """Test cases for BatchProcessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.processor = BatchProcessor(output_dir=self.temp_dir)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test batch processor initialization."""
        self.assertEqual(self.processor.output_dir, self.temp_dir)
        self.assertTrue(os.path.exists(self.temp_dir))
    
    @patch('cv2.VideoCapture')
    def test_validate_video_file_success(self, mock_cv2_cap):
        """Test successful video file validation."""
        # Mock video capture
        mock_cap = Mock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            1: 1000,  # CAP_PROP_FRAME_COUNT
            5: 30.0,  # CAP_PROP_FPS
            3: 1920,  # CAP_PROP_FRAME_WIDTH
            4: 1080   # CAP_PROP_FRAME_HEIGHT
        }.get(prop, 0)
        mock_cv2_cap.return_value = mock_cap
        
        with patch('os.path.exists', return_value=True):
            result = self.processor.validate_video_file("test_video.mp4")
        
        self.assertTrue(result["valid"])
        self.assertIsNone(result["error"])
        self.assertEqual(result["info"]["total_frames"], 1000)
        self.assertEqual(result["info"]["fps"], 30.0)
    
    def test_validate_video_file_not_found(self):
        """Test validation of non-existent file."""
        result = self.processor.validate_video_file("nonexistent.mp4")
        
        self.assertFalse(result["valid"])
        self.assertEqual(result["error"], "File not found")


class TestFrameExtractor(unittest.TestCase):
    """Test cases for FrameExtractor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.extractor = FrameExtractor(cache_dir=self.temp_dir)
        self.test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_initialization(self):
        """Test frame extractor initialization."""
        self.assertEqual(self.extractor.cache_dir, self.temp_dir)
        self.assertTrue(os.path.exists(self.temp_dir))
        self.assertEqual(len(self.extractor.frame_index), 0)
    
    def test_extract_frame(self):
        """Test frame extraction."""
        frame_id = self.extractor.extract_frame(
            self.test_frame, "test_video.mp4", 100, 3.33
        )
        
        self.assertIsNotNone(frame_id)
        self.assertIn(frame_id, self.extractor.frame_index)
        
        metadata = self.extractor.frame_index[frame_id]
        self.assertEqual(metadata["video_path"], "test_video.mp4")
        self.assertEqual(metadata["frame_number"], 100)
        self.assertEqual(metadata["timestamp"], 3.33)
    
    def test_cache_frame(self):
        """Test frame caching."""
        # First extract a frame
        frame_id = self.extractor.extract_frame(
            self.test_frame, "test_video.mp4", 100, 3.33
        )
        
        # Cache the frame
        success = self.extractor.cache_frame(frame_id, self.test_frame)
        self.assertTrue(success)
        
        # Check metadata was updated
        metadata = self.extractor.frame_index[frame_id]
        self.assertTrue(metadata["cached"])
        self.assertIsNotNone(metadata["cache_path"])
        self.assertTrue(os.path.exists(metadata["cache_path"]))
    
    def test_get_cached_frame(self):
        """Test retrieving cached frame."""
        # Extract and cache a frame
        frame_id = self.extractor.extract_frame(
            self.test_frame, "test_video.mp4", 100, 3.33
        )
        self.extractor.cache_frame(frame_id, self.test_frame)
        
        # Retrieve cached frame
        cached_frame = self.extractor.get_cached_frame(frame_id)
        self.assertIsNotNone(cached_frame)
        self.assertEqual(cached_frame.shape, self.test_frame.shape)
    
    def test_get_frames_by_video(self):
        """Test getting frames by video path."""
        # Extract frames from different videos
        frame_id1 = self.extractor.extract_frame(
            self.test_frame, "video1.mp4", 100, 3.33
        )
        frame_id2 = self.extractor.extract_frame(
            self.test_frame, "video2.mp4", 200, 6.66
        )
        frame_id3 = self.extractor.extract_frame(
            self.test_frame, "video1.mp4", 101, 3.36
        )
        
        # Get frames for video1
        video1_frames = self.extractor.get_frames_by_video("video1.mp4")
        self.assertEqual(len(video1_frames), 2)
        self.assertIn(frame_id1, video1_frames)
        self.assertIn(frame_id3, video1_frames)
        self.assertNotIn(frame_id2, video1_frames)
    
    def test_get_frames_by_timerange(self):
        """Test getting frames by time range."""
        # Extract frames at different timestamps
        frame_id1 = self.extractor.extract_frame(
            self.test_frame, "video.mp4", 100, 1.0
        )
        frame_id2 = self.extractor.extract_frame(
            self.test_frame, "video.mp4", 200, 5.0
        )
        frame_id3 = self.extractor.extract_frame(
            self.test_frame, "video.mp4", 300, 10.0
        )
        
        # Get frames in time range 2.0 to 8.0
        frames_in_range = self.extractor.get_frames_by_timerange("video.mp4", 2.0, 8.0)
        self.assertEqual(len(frames_in_range), 1)
        self.assertIn(frame_id2, frames_in_range)
        self.assertNotIn(frame_id1, frames_in_range)
        self.assertNotIn(frame_id3, frames_in_range)
    
    def test_get_cache_stats(self):
        """Test cache statistics."""
        # Extract and cache some frames
        frame_id1 = self.extractor.extract_frame(
            self.test_frame, "video.mp4", 100, 1.0
        )
        frame_id2 = self.extractor.extract_frame(
            self.test_frame, "video.mp4", 200, 2.0
        )
        
        self.extractor.cache_frame(frame_id1, self.test_frame)
        
        stats = self.extractor.get_cache_stats()
        self.assertEqual(stats["total_frames"], 2)
        self.assertEqual(stats["cached_frames"], 1)
        self.assertEqual(stats["cache_hit_rate"], 0.5)
        self.assertGreater(stats["cache_size_mb"], 0)


if __name__ == '__main__':
    unittest.main()