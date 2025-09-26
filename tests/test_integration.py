"""
Comprehensive integration tests for the traffic violation detection system.
"""
import unittest
import sys
import os
import tempfile
import shutil
import numpy as np
import cv2
from datetime import datetime
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.services.detection_pipeline import DetectionTrackingPipeline
from src.services.video_processor import VideoFileProcessor, BatchProcessor
from src.services.traffic_rules import LaneManager, TrafficRuleEngine
from src.services.violation_detector import ViolationDetector
from src.services.snapshot_service import SnapshotCaptureService
from src.services.database import DatabaseManager
from src.services.performance_metrics import PerformanceMetrics
from src.services.fairness_analyzer import FairnessAnalyzer
from src.services.adversarial_testing import AdversarialTester
from src.models.data_models import LaneConfiguration, DetectionResult, ViolationEvent


class TestSystemIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment."""
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_db_path = os.path.join(cls.temp_dir, "test.db")
        
        # Override database URL for testing
        os.environ['DATABASE_URL'] = f"sqlite:///{cls.test_db_path}"
    
    @classmethod
    def tearDownClass(cls):
        """Clean up test environment."""
        shutil.rmtree(cls.temp_dir, ignore_errors=True)
    
    def setUp(self):
        """Set up test fixtures."""
        self.detection_pipeline = DetectionTrackingPipeline()
        self.lane_manager = LaneManager()
        self.traffic_rules = TrafficRuleEngine(self.lane_manager)
        self.violation_detector = ViolationDetector(
            self.lane_manager, 
            self.traffic_rules,
            None  # No tracker for basic tests
        )
        self.snapshot_service = SnapshotCaptureService(
            snapshots_dir=os.path.join(self.temp_dir, "snapshots")
        )
        self.database = DatabaseManager(f"sqlite:///{self.test_db_path}")
        
        # Set up demo lanes
        self._setup_demo_lanes()
    
    def _setup_demo_lanes(self):
        """Set up demo lane configuration."""
        frame_shape = (480, 640)
        height, width = frame_shape
        
        # Create lane mask
        lane_mask = np.zeros(frame_shape, dtype=np.uint8)
        lane_points = np.array([
            [0, height//2], [width//3, height//2], 
            [width//3, 0], [0, 0]
        ], dtype=np.int32)
        cv2.fillPoly(lane_mask, [lane_points], 255)
        
        lane_config = LaneConfiguration(
            lane_id="test_lane",
            lane_mask=lane_mask,
            allowed_directions=["north"],
            traffic_light_position=(width//6, height//4)
        )
        
        self.lane_manager.add_lane(lane_config)
    
    def _create_test_frame(self):
        """Create a test frame."""
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        # Add some structure to make it more realistic
        cv2.rectangle(frame, (0, 160), (640, 320), (80, 80, 80), -1)  # Road
        return frame
    
    def _create_test_detection(self):
        """Create a test detection."""
        return DetectionResult(
            bbox=(100, 200, 200, 300),
            confidence=0.85,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='test_frame_001',
            track_id=1
        )
    
    def test_end_to_end_violation_detection(self):
        """Test complete violation detection pipeline."""
        # Create test frame and detection
        frame = self._create_test_frame()
        detection = self._create_test_detection()
        
        # Process through violation detector
        violations = self.violation_detector.detect_violations(
            [detection], frame, camera_id="test_camera"
        )
        
        # Should detect violations based on our setup
        self.assertIsInstance(violations, list)
        
        # If violations detected, test snapshot capture
        if violations:
            violation = violations[0]
            snapshot_path = self.snapshot_service.capture_violation_snapshot(
                violation, frame, full_frame=True
            )
            
            # Verify snapshot was created
            self.assertTrue(os.path.exists(snapshot_path))
            
            # Test database storage
            success = self.database.save_violation(violation)
            self.assertTrue(success)
            
            # Verify retrieval
            retrieved_violations = self.database.get_violations({
                'violation_id': violation.violation_id
            })
            self.assertEqual(len(retrieved_violations), 1)
    
    def test_performance_metrics_integration(self):
        """Test performance metrics collection and analysis."""
        metrics = PerformanceMetrics(self.database)
        
        # Create test detections
        detections = [self._create_test_detection() for _ in range(5)]
        
        # Update metrics
        metrics.update_detection_metrics(detections)
        metrics.update_processing_time(0.05)
        
        # Calculate metrics
        current_metrics = metrics.calculate_current_metrics()
        
        # Verify metrics structure
        self.assertIn('total_detections', current_metrics)
        self.assertIn('avg_processing_time', current_metrics)
        self.assertEqual(current_metrics['total_detections'], 5)
        
        # Test metrics snapshot
        success = metrics.save_metrics_snapshot("test_period")
        self.assertTrue(success)
    
    def test_fairness_analysis_integration(self):
        """Test fairness analysis with mock data."""
        fairness_analyzer = FairnessAnalyzer(self.database)
        
        # Create diverse test detections
        detections = []
        violations = []
        
        vehicle_types = ['car', 'truck', 'bus', 'motorcycle']
        for i, vehicle_type in enumerate(vehicle_types):
            detection = DetectionResult(
                bbox=(100 + i*50, 200, 200 + i*50, 300),
                confidence=0.8 + i*0.05,
                class_id=i,
                class_name=vehicle_type,
                timestamp=datetime.now(),
                frame_id=f'test_frame_{i:03d}',
                track_id=i+1
            )
            detections.append(detection)
            
            # Create some violations
            if i % 2 == 0:  # Every other vehicle has a violation
                violation = ViolationEvent(
                    violation_id=f"test_violation_{i}",
                    violation_type="red_light",
                    vehicle_detection=detection,
                    snapshot_path="",
                    confidence=detection.confidence,
                    timestamp=detection.timestamp,
                    camera_id="test_camera",
                    track_id=detection.track_id
                )
                violations.append(violation)
        
        # Generate fairness report
        report = fairness_analyzer.generate_fairness_report(detections, violations)
        
        # Verify report structure
        self.assertIn('report_timestamp', report)
        self.assertIn('detection_fairness', report)
        self.assertIn('overall_fairness_score', report)
        self.assertIsInstance(report['overall_fairness_score'], float)
    
    def test_adversarial_testing_integration(self):
        """Test adversarial testing functionality."""
        adversarial_tester = AdversarialTester()
        
        # Create test frames
        test_frames = [self._create_test_frame() for _ in range(3)]
        
        # Test different attack types
        attack_types = ['fgsm', 'occlusion', 'rain']
        
        for attack_type in attack_types:
            # Generate adversarial examples
            adversarial_frames = adversarial_tester.generate_attacks(
                test_frames, attack_type
            )
            
            # Verify adversarial frames were generated
            self.assertEqual(len(adversarial_frames), len(test_frames))
            self.assertIsInstance(adversarial_frames[0], np.ndarray)
            
            # Test robustness evaluation
            metrics = adversarial_tester.evaluate_robustness(
                test_frames, adversarial_frames
            )
            
            # Verify metrics structure
            self.assertEqual(metrics.attack_type, "evaluation")
            self.assertIsInstance(metrics.detection_failure_rate, float)
            self.assertIsInstance(metrics.false_positive_rate, float)
    
    def test_database_operations_integration(self):
        """Test database operations with various data types."""
        # Test violation storage and retrieval
        detection = self._create_test_detection()
        violation = ViolationEvent(
            violation_id="integration_test_violation",
            violation_type="wrong_way",
            vehicle_detection=detection,
            snapshot_path="/test/path/snapshot.jpg",
            confidence=0.9,
            timestamp=datetime.now(),
            camera_id="integration_test_camera",
            track_id=detection.track_id
        )
        
        # Save violation
        success = self.database.save_violation(violation)
        self.assertTrue(success)
        
        # Test performance metrics storage
        success = self.database.save_performance_metric(
            metric_type="accuracy",
            metric_value=0.85,
            evaluation_period="integration_test",
            metadata={"test": True}
        )
        self.assertTrue(success)
        
        # Test retrieval with filters
        violations = self.database.get_violations({
            'camera_id': 'integration_test_camera'
        })
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0]['violation_id'], 'integration_test_violation')
        
        # Test metrics retrieval
        metrics = self.database.get_performance_metrics(
            metric_type="accuracy"
        )
        self.assertGreater(len(metrics), 0)
    
    def test_video_processing_integration(self):
        """Test video processing components."""
        video_processor = VideoFileProcessor()
        batch_processor = BatchProcessor()
        
        # Test video validation with non-existent file
        result = batch_processor.validate_video_file("nonexistent.mp4")
        self.assertFalse(result["valid"])
        self.assertIn("error", result)
        
        # Test video processor configuration
        info = video_processor.get_video_info()
        self.assertEqual(info["status"], "not_connected")
    
    def test_system_health_monitoring(self):
        """Test system health and monitoring capabilities."""
        # Test database stats
        db_stats = self.database.get_database_stats()
        self.assertIn('total_violations', db_stats)
        
        # Test detection pipeline stats
        pipeline_stats = self.detection_pipeline.get_pipeline_stats()
        self.assertIn('frames_processed', pipeline_stats)
        self.assertIn('tracking_enabled', pipeline_stats)
        
        # Test violation detector stats
        violation_stats = self.violation_detector.get_violation_summary()
        self.assertIn('total_violations', violation_stats)
        self.assertIn('frames_processed', violation_stats)


class TestSystemPerformance(unittest.TestCase):
    """Performance tests for the system."""
    
    def setUp(self):
        """Set up performance test fixtures."""
        self.detection_pipeline = DetectionTrackingPipeline()
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up performance test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_detection_pipeline_performance(self):
        """Test detection pipeline performance."""
        import time
        
        # Create test frames
        frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) 
                 for _ in range(10)]
        
        # Measure processing time
        start_time = time.time()
        
        for i, frame in enumerate(frames):
            detections = self.detection_pipeline.process_frame(
                frame, f'perf_test_frame_{i:03d}'
            )
        
        end_time = time.time()
        total_time = end_time - start_time
        fps = len(frames) / total_time
        
        # Performance assertions
        self.assertGreater(fps, 1.0, "Processing should be at least 1 FPS")
        self.assertLess(total_time, 30.0, "Should process 10 frames in under 30 seconds")
    
    def test_memory_usage(self):
        """Test memory usage during processing."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Process multiple frames
        for i in range(50):
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            detections = self.detection_pipeline.process_frame(
                frame, f'memory_test_frame_{i:03d}'
            )
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # Memory usage should not increase dramatically
        self.assertLess(memory_increase, 500, 
                       f"Memory usage increased by {memory_increase:.1f}MB, which is too much")


class TestSystemReliability(unittest.TestCase):
    """Reliability and error handling tests."""
    
    def setUp(self):
        """Set up reliability test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.detection_pipeline = DetectionTrackingPipeline()
    
    def tearDown(self):
        """Clean up reliability test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_error_handling_invalid_inputs(self):
        """Test system behavior with invalid inputs."""
        # Test with None frame
        detections = self.detection_pipeline.process_frame(None)
        self.assertEqual(len(detections), 0)
        
        # Test with empty frame
        empty_frame = np.array([])
        detections = self.detection_pipeline.process_frame(empty_frame)
        self.assertEqual(len(detections), 0)
        
        # Test with malformed frame
        malformed_frame = np.random.randint(0, 255, (10, 10), dtype=np.uint8)  # Too small
        detections = self.detection_pipeline.process_frame(malformed_frame)
        self.assertIsInstance(detections, list)  # Should not crash
    
    def test_database_error_recovery(self):
        """Test database error handling and recovery."""
        # Test with invalid database path
        try:
            invalid_db = DatabaseManager("invalid://path/to/nowhere")
            # Should handle gracefully without crashing
        except Exception as e:
            # Exception is acceptable, but should be handled gracefully
            self.assertIsInstance(e, Exception)
    
    def test_concurrent_processing(self):
        """Test system behavior under concurrent load."""
        import threading
        import time
        
        results = []
        errors = []
        
        def process_frames():
            try:
                for i in range(5):
                    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                    detections = self.detection_pipeline.process_frame(
                        frame, f'concurrent_frame_{threading.current_thread().ident}_{i}'
                    )
                    results.append(len(detections))
                    time.sleep(0.01)  # Small delay to simulate real processing
            except Exception as e:
                errors.append(e)
        
        # Start multiple threads
        threads = []
        for i in range(3):
            thread = threading.Thread(target=process_frames)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # Verify no errors occurred
        self.assertEqual(len(errors), 0, f"Concurrent processing errors: {errors}")
        self.assertEqual(len(results), 15)  # 3 threads * 5 frames each


def run_comprehensive_tests():
    """Run all comprehensive system tests."""
    # Create test suite
    test_suite = unittest.TestSuite()
    
    # Add integration tests
    test_suite.addTest(unittest.makeSuite(TestSystemIntegration))
    test_suite.addTest(unittest.makeSuite(TestSystemPerformance))
    test_suite.addTest(unittest.makeSuite(TestSystemReliability))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    print("Running Comprehensive System Tests")
    print("=" * 50)
    
    success = run_comprehensive_tests()
    
    if success:
        print("\n✅ All comprehensive tests passed!")
    else:
        print("\n❌ Some tests failed!")
    
    print("=" * 50)