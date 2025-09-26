"""
Unit tests for data models.
"""
import unittest
import numpy as np
from datetime import datetime

from src.models.data_models import (
    DetectionResult, ViolationEvent, ExplanationResult, 
    RobustnessMetrics, TrafficRule, LaneConfiguration
)


class TestDetectionResult(unittest.TestCase):
    """Test cases for DetectionResult."""
    
    def test_valid_detection_result(self):
        """Test creating a valid detection result."""
        detection = DetectionResult(
            bbox=(100, 100, 200, 200),
            confidence=0.8,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='frame_001'
        )
        
        self.assertEqual(detection.bbox, (100, 100, 200, 200))
        self.assertEqual(detection.confidence, 0.8)
        self.assertEqual(detection.class_name, 'car')
    
    def test_invalid_confidence(self):
        """Test detection result with invalid confidence."""
        with self.assertRaises(ValueError):
            DetectionResult(
                bbox=(100, 100, 200, 200),
                confidence=1.5,  # Invalid confidence > 1
                class_id=2,
                class_name='car',
                timestamp=datetime.now(),
                frame_id='frame_001'
            )
        
        with self.assertRaises(ValueError):
            DetectionResult(
                bbox=(100, 100, 200, 200),
                confidence=-0.1,  # Invalid confidence < 0
                class_id=2,
                class_name='car',
                timestamp=datetime.now(),
                frame_id='frame_001'
            )
    
    def test_invalid_bbox(self):
        """Test detection result with invalid bbox."""
        # Invalid bbox length
        with self.assertRaises(ValueError):
            DetectionResult(
                bbox=(100, 100, 200),  # Only 3 coordinates
                confidence=0.8,
                class_id=2,
                class_name='car',
                timestamp=datetime.now(),
                frame_id='frame_001'
            )
        
        # Invalid bbox coordinates (x1 >= x2)
        with self.assertRaises(ValueError):
            DetectionResult(
                bbox=(200, 100, 100, 200),  # x1 >= x2
                confidence=0.8,
                class_id=2,
                class_name='car',
                timestamp=datetime.now(),
                frame_id='frame_001'
            )


class TestViolationEvent(unittest.TestCase):
    """Test cases for ViolationEvent."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.detection = DetectionResult(
            bbox=(100, 100, 200, 200),
            confidence=0.8,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='frame_001'
        )
    
    def test_valid_violation_event(self):
        """Test creating a valid violation event."""
        violation = ViolationEvent(
            violation_id='violation_001',
            violation_type='red_light',
            vehicle_detection=self.detection,
            snapshot_path='/path/to/snapshot.jpg',
            confidence=0.9,
            timestamp=datetime.now(),
            camera_id='camera_001'
        )
        
        self.assertEqual(violation.violation_type, 'red_light')
        self.assertEqual(violation.confidence, 0.9)
    
    def test_invalid_violation_type(self):
        """Test violation event with invalid type."""
        with self.assertRaises(ValueError):
            ViolationEvent(
                violation_id='violation_001',
                violation_type='invalid_type',  # Invalid type
                vehicle_detection=self.detection,
                snapshot_path='/path/to/snapshot.jpg',
                confidence=0.9,
                timestamp=datetime.now(),
                camera_id='camera_001'
            )
    
    def test_invalid_violation_confidence(self):
        """Test violation event with invalid confidence."""
        with self.assertRaises(ValueError):
            ViolationEvent(
                violation_id='violation_001',
                violation_type='red_light',
                vehicle_detection=self.detection,
                snapshot_path='/path/to/snapshot.jpg',
                confidence=1.5,  # Invalid confidence
                timestamp=datetime.now(),
                camera_id='camera_001'
            )


class TestExplanationResult(unittest.TestCase):
    """Test cases for ExplanationResult."""
    
    def test_valid_explanation_result(self):
        """Test creating a valid explanation result."""
        explanation = ExplanationResult(
            explanation_type='shap',
            feature_importance=np.array([0.1, 0.2, 0.3]),
            visualization_path='/path/to/viz.jpg',
            confidence_contribution={'region_1': 0.5, 'region_2': 0.3},
            timestamp=datetime.now()
        )
        
        self.assertEqual(explanation.explanation_type, 'shap')
        self.assertTrue(np.array_equal(explanation.feature_importance, np.array([0.1, 0.2, 0.3])))
    
    def test_invalid_explanation_type(self):
        """Test explanation result with invalid type."""
        with self.assertRaises(ValueError):
            ExplanationResult(
                explanation_type='invalid_type',  # Invalid type
                feature_importance=np.array([0.1, 0.2, 0.3]),
                visualization_path='/path/to/viz.jpg',
                confidence_contribution={'region_1': 0.5},
                timestamp=datetime.now()
            )


class TestRobustnessMetrics(unittest.TestCase):
    """Test cases for RobustnessMetrics."""
    
    def test_valid_robustness_metrics(self):
        """Test creating valid robustness metrics."""
        metrics = RobustnessMetrics(
            attack_type='fgsm',
            detection_failure_rate=0.1,
            false_positive_rate=0.05,
            map_drop_percentage=15.0,
            confidence_shift=-0.2,
            evaluation_timestamp=datetime.now()
        )
        
        self.assertEqual(metrics.attack_type, 'fgsm')
        self.assertEqual(metrics.detection_failure_rate, 0.1)
    
    def test_invalid_failure_rate(self):
        """Test robustness metrics with invalid failure rate."""
        with self.assertRaises(ValueError):
            RobustnessMetrics(
                attack_type='fgsm',
                detection_failure_rate=1.5,  # Invalid rate > 1
                false_positive_rate=0.05,
                map_drop_percentage=15.0,
                confidence_shift=-0.2,
                evaluation_timestamp=datetime.now()
            )


class TestTrafficRule(unittest.TestCase):
    """Test cases for TrafficRule."""
    
    def test_valid_traffic_rule(self):
        """Test creating a valid traffic rule."""
        rule = TrafficRule(
            rule_id='rule_001',
            rule_type='red_light',
            parameters={'threshold': 0.8, 'grace_period': 2.0},
            enabled=True
        )
        
        self.assertEqual(rule.rule_type, 'red_light')
        self.assertTrue(rule.enabled)
    
    def test_invalid_rule_type(self):
        """Test traffic rule with invalid type."""
        with self.assertRaises(ValueError):
            TrafficRule(
                rule_id='rule_001',
                rule_type='invalid_type',  # Invalid type
                parameters={'threshold': 0.8},
                enabled=True
            )


class TestLaneConfiguration(unittest.TestCase):
    """Test cases for LaneConfiguration."""
    
    def test_valid_lane_configuration(self):
        """Test creating a valid lane configuration."""
        lane_mask = np.zeros((480, 640), dtype=np.uint8)
        config = LaneConfiguration(
            lane_id='lane_001',
            lane_mask=lane_mask,
            allowed_directions=['north', 'south'],
            traffic_light_position=(320, 100)
        )
        
        self.assertEqual(config.lane_id, 'lane_001')
        self.assertEqual(config.allowed_directions, ['north', 'south'])
    
    def test_invalid_lane_mask(self):
        """Test lane configuration with invalid mask."""
        # 3D mask instead of 2D
        invalid_mask = np.zeros((480, 640, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            LaneConfiguration(
                lane_id='lane_001',
                lane_mask=invalid_mask,
                allowed_directions=['north']
            )
    
    def test_empty_allowed_directions(self):
        """Test lane configuration with empty allowed directions."""
        lane_mask = np.zeros((480, 640), dtype=np.uint8)
        with self.assertRaises(ValueError):
            LaneConfiguration(
                lane_id='lane_001',
                lane_mask=lane_mask,
                allowed_directions=[]  # Empty directions
            )


if __name__ == '__main__':
    unittest.main()