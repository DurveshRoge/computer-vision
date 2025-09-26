"""
Unit tests for YOLOv8 detector.
"""
import unittest
import numpy as np
from datetime import datetime
from unittest.mock import Mock, patch, MagicMock

from src.detection.yolo_detector import YOLOv8Detector
from src.models.data_models import DetectionResult


class TestYOLOv8Detector(unittest.TestCase):
    """Test cases for YOLOv8Detector."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.detector = YOLOv8Detector(confidence_threshold=0.5)
        self.test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    def test_initialization(self):
        """Test detector initialization."""
        self.assertEqual(self.detector.confidence_threshold, 0.5)
        self.assertEqual(self.detector.model_path, "yolov8n.pt")
        self.assertIsNone(self.detector.model)
    
    def test_confidence_threshold_validation(self):
        """Test confidence threshold validation."""
        # Valid threshold
        self.detector.set_confidence_threshold(0.7)
        self.assertEqual(self.detector.get_confidence_threshold(), 0.7)
        
        # Invalid thresholds
        with self.assertRaises(ValueError):
            self.detector.set_confidence_threshold(-0.1)
        
        with self.assertRaises(ValueError):
            self.detector.set_confidence_threshold(1.1)
    
    @patch('src.detection.yolo_detector.YOLO')
    def test_load_model_success(self, mock_yolo):
        """Test successful model loading."""
        mock_model = Mock()
        mock_yolo.return_value = mock_model
        
        result = self.detector.load_model("test_model.pt")
        
        self.assertTrue(result)
        mock_yolo.assert_called_once_with("test_model.pt")
        self.assertEqual(self.detector.model, mock_model)
    
    @patch('src.detection.yolo_detector.YOLO')
    def test_load_model_failure(self, mock_yolo):
        """Test model loading failure."""
        mock_yolo.side_effect = Exception("Model loading failed")
        
        result = self.detector.load_model("invalid_model.pt")
        
        self.assertFalse(result)
        self.assertIsNone(self.detector.model)
    
    @patch('src.detection.yolo_detector.YOLO')
    def test_detect_vehicles_success(self, mock_yolo):
        """Test successful vehicle detection."""
        # Mock YOLO model and results
        mock_model = Mock()
        mock_yolo.return_value = mock_model
        
        # Mock detection results
        mock_box = Mock()
        mock_box.xyxy = [Mock()]
        mock_box.xyxy[0].cpu.return_value.numpy.return_value = np.array([100, 100, 200, 200])
        mock_box.conf = [Mock()]
        mock_box.conf[0].cpu.return_value.numpy.return_value = 0.8
        mock_box.cls = [Mock()]
        mock_box.cls[0].cpu.return_value.numpy.return_value = 2  # car class
        
        mock_result = Mock()
        mock_result.boxes = [mock_box]
        mock_model.return_value = [mock_result]
        
        # Load model and detect
        self.detector.load_model("test_model.pt")
        detections = self.detector.detect_vehicles(self.test_frame)
        
        # Verify results
        self.assertEqual(len(detections), 1)
        detection = detections[0]
        self.assertEqual(detection.bbox, (100, 100, 200, 200))
        self.assertEqual(detection.confidence, 0.8)
        self.assertEqual(detection.class_id, 2)
        self.assertEqual(detection.class_name, 'car')
        self.assertIsInstance(detection.timestamp, datetime)
    
    def test_detect_vehicles_no_model(self):
        """Test detection without loaded model."""
        detections = self.detector.detect_vehicles(self.test_frame)
        self.assertEqual(len(detections), 0)
    
    def test_visualize_detections(self):
        """Test detection visualization."""
        detection = DetectionResult(
            bbox=(50, 50, 150, 150),
            confidence=0.9,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='test_frame'
        )
        
        vis_frame = self.detector.visualize_detections(self.test_frame, [detection])
        
        # Check that frame dimensions are preserved
        self.assertEqual(vis_frame.shape, self.test_frame.shape)
        # Check that frame was modified (not equal to original)
        self.assertFalse(np.array_equal(vis_frame, self.test_frame))
    
    def test_get_model_info_not_loaded(self):
        """Test model info when model not loaded."""
        info = self.detector.get_model_info()
        self.assertEqual(info["status"], "not_loaded")
    
    @patch('src.detection.yolo_detector.YOLO')
    def test_get_model_info_loaded(self, mock_yolo):
        """Test model info when model is loaded."""
        mock_model = Mock()
        mock_yolo.return_value = mock_model
        
        self.detector.load_model("test_model.pt")
        info = self.detector.get_model_info()
        
        self.assertEqual(info["status"], "loaded")
        self.assertEqual(info["model_path"], "test_model.pt")
        self.assertEqual(info["confidence_threshold"], 0.5)
        self.assertIn("car", info["supported_classes"])


if __name__ == '__main__':
    unittest.main()