"""
Unit tests for detection and tracking pipeline.
"""
import unittest
import numpy as np
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock

from src.services.detection_pipeline import DetectionTrackingPipeline
from src.models.data_models import DetectionResult


class TestDetectionTrackingPipeline(unittest.TestCase):
    """Test cases for DetectionTrackingPipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Mock the detector and tracker to avoid dependencies
        with patch('src.services.detection_pipeline.YOLOv8Detector'), \
             patch('src.services.detection_pipeline.VehicleTracker'):
            self.pipeline = DetectionTrackingPipeline()
    
    def test_initialization(self):
        """Test pipeline initialization."""
        self.assertIsNotNone(self.pipeline.detector)
        self.assertEqual(self.pipeline.frame_count, 0)
        self.assertEqual(self.pipeline.detection_stats["frames_processed"], 0)
    
    @patch('src.services.detection_pipeline.YOLOv8Detector')
    @patch('src.services.detection_pipeline.VehicleTracker')
    def test_process_frame_no_detections(self, mock_tracker_class, mock_detector_class):
        """Test processing frame with no detections."""
        # Mock detector to return no detections
        mock_detector = Mock()
        mock_detector.detect_vehicles.return_value = []
        mock_detector_class.return_value = mock_detector
        
        # Mock tracker
        mock_tracker = Mock()
        mock_tracker.update_tracks.return_value = []
        mock_tracker_class.return_value = mock_tracker
        
        pipeline = DetectionTrackingPipeline()
        pipeline.tracking_enabled = True
        pipeline.tracker = mock_tracker
        
        result = pipeline.process_frame(self.test_frame)
        
        self.assertEqual(len(result), 0)
        self.assertEqual(pipeline.frame_count, 1)
        mock_tracker.update_tracks.assert_called_once_with([])
    
    @patch('src.services.detection_pipeline.YOLOv8Detector')
    @patch('src.services.detection_pipeline.VehicleTracker')
    def test_process_frame_with_detections(self, mock_tracker_class, mock_detector_class):
        """Test processing frame with detections."""
        # Create mock detection
        mock_detection = DetectionResult(
            bbox=(100, 100, 200, 200),
            confidence=0.8,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='test_frame'
        )
        
        # Mock detector
        mock_detector = Mock()
        mock_detector.detect_vehicles.return_value = [mock_detection]
        mock_detector_class.return_value = mock_detector
        
        # Mock tracker
        tracked_detection = DetectionResult(
            bbox=(100, 100, 200, 200),
            confidence=0.8,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='test_frame',
            track_id=1
        )
        mock_tracker = Mock()
        mock_tracker.update_tracks.return_value = [tracked_detection]
        mock_tracker_class.return_value = mock_tracker
        
        pipeline = DetectionTrackingPipeline()
        pipeline.tracking_enabled = True
        pipeline.tracker = mock_tracker
        
        result = pipeline.process_frame(self.test_frame, "test_frame")
        
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].track_id, 1)
        self.assertEqual(pipeline.frame_count, 1)
        mock_tracker.update_tracks.assert_called_once()
    
    @patch('src.services.detection_pipeline.YOLOv8Detector')
    def test_process_frame_without_tracking(self, mock_detector_class):
        """Test processing frame without tracking enabled."""
        # Create mock detection
        mock_detection = DetectionResult(
            bbox=(100, 100, 200, 200),
            confidence=0.8,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='test_frame'
        )
        
        # Mock detector
        mock_detector = Mock()
        mock_detector.detect_vehicles.return_value = [mock_detection]
        mock_detector_class.return_value = mock_detector
        
        pipeline = DetectionTrackingPipeline()
        pipeline.tracking_enabled = False
        pipeline.tracker = None
        
        result = pipeline.process_frame(self.test_frame, "test_frame")
        
        self.assertEqual(len(result), 1)
        self.assertIsNone(result[0].track_id)
        self.assertEqual(pipeline.frame_count, 1)
    
    def test_process_frame_batch(self):
        """Test batch frame processing."""
        frames = [self.test_frame, self.test_frame, self.test_frame]
        frame_ids = ["frame_1", "frame_2", "frame_3"]
        
        # Mock process_frame method
        self.pipeline.process_frame = Mock(return_value=[])
        
        result = self.pipeline.process_frame_batch(frames, frame_ids)
        
        self.assertEqual(len(result), 3)
        self.assertEqual(self.pipeline.process_frame.call_count, 3)
    
    def test_process_empty_frame(self):
        """Test processing empty frame."""
        empty_frame = np.array([])
        
        result = self.pipeline.process_frame(empty_frame)
        
        self.assertEqual(len(result), 0)
    
    @patch('src.services.detection_pipeline.VehicleTracker')
    def test_get_track_info_tracking_disabled(self, mock_tracker_class):
        """Test getting track info when tracking is disabled."""
        pipeline = DetectionTrackingPipeline()
        pipeline.tracking_enabled = False
        
        result = pipeline.get_track_info(1)
        
        self.assertIsNone(result)
    
    @patch('src.services.detection_pipeline.YOLOv8Detector')
    @patch('src.services.detection_pipeline.VehicleTracker')
    def test_get_track_info_with_tracking(self, mock_tracker_class, mock_detector_class):
        """Test getting track info when tracking is enabled."""
        # Mock detection for track history
        mock_detection = DetectionResult(
            bbox=(100, 100, 200, 200),
            confidence=0.8,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='test_frame',
            track_id=1
        )
        
        # Mock tracker
        mock_tracker = Mock()
        mock_tracker.get_track_history.return_value = [mock_detection]
        mock_tracker.get_track_trajectory.return_value = [{'bbox': (100, 100, 200, 200)}]
        mock_tracker.get_track_velocity.return_value = (5.0, -2.0)
        mock_tracker.get_track_direction.return_value = 'northeast'
        mock_tracker_class.return_value = mock_tracker
        
        pipeline = DetectionTrackingPipeline()
        pipeline.tracking_enabled = True
        pipeline.tracker = mock_tracker
        
        result = pipeline.get_track_info(1)
        
        self.assertIsNotNone(result)
        self.assertEqual(result["track_id"], 1)
        self.assertEqual(result["vehicle_class"], 'car')
        self.assertEqual(result["track_length"], 1)
        self.assertEqual(result["velocity"], (5.0, -2.0))
        self.assertEqual(result["direction"], 'northeast')
    
    def test_reset_pipeline(self):
        """Test pipeline reset."""
        # Set some state
        self.pipeline.frame_count = 10
        self.pipeline.detection_stats["frames_processed"] = 10
        
        # Mock tracker
        mock_tracker = Mock()
        self.pipeline.tracker = mock_tracker
        self.pipeline.tracking_enabled = True
        
        self.pipeline.reset_pipeline()
        
        self.assertEqual(self.pipeline.frame_count, 0)
        self.assertEqual(self.pipeline.detection_stats["frames_processed"], 0)
        mock_tracker.reset_tracks.assert_called_once()
    
    def test_get_pipeline_stats(self):
        """Test getting pipeline statistics."""
        # Set some state
        self.pipeline.detection_stats = {
            "frames_processed": 10,
            "total_detections": 25,
            "tracked_detections": 20
        }
        
        # Mock detector
        mock_detector = Mock()
        mock_detector.get_model_info.return_value = {"status": "loaded"}
        self.pipeline.detector = mock_detector
        
        # Mock tracker
        mock_tracker = Mock()
        mock_tracker.get_track_stats.return_value = {
            "active_tracks": 5,
            "total_tracks": 15,
            "average_track_length": 3.2
        }
        self.pipeline.tracker = mock_tracker
        self.pipeline.tracking_enabled = True
        
        stats = self.pipeline.get_pipeline_stats()
        
        self.assertEqual(stats["frames_processed"], 10)
        self.assertEqual(stats["total_detections"], 25)
        self.assertEqual(stats["detections_per_frame"], 2.5)
        self.assertEqual(stats["tracking_success_rate"], 0.8)
        self.assertEqual(stats["active_tracks"], 5)
    
    def test_update_confidence_threshold(self):
        """Test updating confidence threshold."""
        # Mock detector
        mock_detector = Mock()
        self.pipeline.detector = mock_detector
        
        self.pipeline.update_confidence_threshold(0.7)
        
        self.assertEqual(self.pipeline.confidence_threshold, 0.7)
        mock_detector.set_confidence_threshold.assert_called_once_with(0.7)


if __name__ == '__main__':
    unittest.main()