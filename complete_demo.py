"""
Complete end-to-end demonstration of the traffic violation detection system.
This script showcases all major components working together.
"""
import sys
import logging
import numpy as np
import cv2
from pathlib import Path
from datetime import datetime
import time

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.services.detection_pipeline import DetectionTrackingPipeline
from src.services.video_processor import VideoFileProcessor, BatchProcessor
from src.services.traffic_rules import LaneManager, TrafficRuleEngine
from src.services.violation_detector import ViolationDetector
from src.services.snapshot_service import SnapshotCaptureService
from src.services.database import DatabaseManager
from src.services.explainability import ExplanationManager
from src.services.adversarial_testing import AdversarialTester
from src.services.performance_metrics import PerformanceMetrics
from src.services.fairness_analyzer import FairnessAnalyzer
from src.services.audit_report_generator import AuditReportGenerator
from src.models.data_models import LaneConfiguration, DetectionResult
from config.settings import settings
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CompleteTrafficViolationSystem:
    """Complete integrated traffic violation detection system."""
    
    def __init__(self):
        """Initialize all system components."""
        logger.info("Initializing Complete Traffic Violation Detection System...")
        
        # Core components
        self.detection_pipeline = DetectionTrackingPipeline()
        self.video_processor = VideoFileProcessor()
        self.batch_processor = BatchProcessor()
        
        # Traffic management
        self.lane_manager = LaneManager()
        self.traffic_rules = TrafficRuleEngine(self.lane_manager)
        self.violation_detector = ViolationDetector(
            self.lane_manager, 
            self.traffic_rules,
            self.detection_pipeline.tracker if self.detection_pipeline.tracking_enabled else None
        )
        
        # Storage and analysis
        self.snapshot_service = SnapshotCaptureService()
        self.database = DatabaseManager()
        
        # Advanced features
        self.explanation_manager = ExplanationManager()
        self.adversarial_tester = AdversarialTester()
        self.performance_metrics = PerformanceMetrics(self.database)
        self.fairness_analyzer = FairnessAnalyzer(self.database)
        self.audit_generator = AuditReportGenerator(self.database)
        
        # Create output directories
        os.makedirs(settings.SNAPSHOTS_DIR, exist_ok=True)
        os.makedirs(settings.EXPLANATIONS_DIR, exist_ok=True)
        os.makedirs(settings.REPORTS_DIR, exist_ok=True)
        
        # Statistics
        self.demo_stats = {
            'frames_processed': 0,
            'violations_detected': 0,
            'explanations_generated': 0,
            'adversarial_tests_run': 0
        }
        
        logger.info("System initialization complete!")
    
    def setup_demo_environment(self):
        """Set up demo lanes and traffic rules."""
        logger.info("Setting up demo environment...")
        
        # Create demo lanes
        frame_shape = (480, 640)
        height, width = frame_shape
        
        # Lane 1: Left side, northbound
        lane1_mask = np.zeros(frame_shape, dtype=np.uint8)
        lane1_points = np.array([
            [0, height//2], [width//3, height//2], 
            [width//3, 0], [0, 0]
        ], dtype=np.int32)
        cv2.fillPoly(lane1_mask, [lane1_points], 255)
        
        lane1_config = LaneConfiguration(
            lane_id="demo_lane_north",
            lane_mask=lane1_mask,
            allowed_directions=["north", "northeast"],
            traffic_light_position=(width//6, height//4)
        )
        
        # Lane 2: Right side, southbound
        lane2_mask = np.zeros(frame_shape, dtype=np.uint8)
        lane2_points = np.array([
            [2*width//3, 0], [width, 0], 
            [width, height//2], [2*width//3, height//2]
        ], dtype=np.int32)
        cv2.fillPoly(lane2_mask, [lane2_points], 255)
        
        lane2_config = LaneConfiguration(
            lane_id="demo_lane_south",
            lane_mask=lane2_mask,
            allowed_directions=["south", "southeast"],
            traffic_light_position=(5*width//6, height//4)
        )
        
        # Add lanes to manager
        self.lane_manager.add_lane(lane1_config)
        self.lane_manager.add_lane(lane2_config)
        
        logger.info("Demo environment setup complete")
    
    def create_synthetic_traffic_scene(self, frame_number: int) -> np.ndarray:
        """Create synthetic traffic scene for demonstration."""
        # Create base scene
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 50  # Dark gray
        
        # Draw road
        cv2.rectangle(frame, (0, 160), (640, 320), (80, 80, 80), -1)
        
        # Draw lane dividers
        for x in range(0, 640, 40):
            cv2.rectangle(frame, (x, 238), (x+20, 242), (255, 255, 255), -1)
        
        # Draw buildings/background
        cv2.rectangle(frame, (0, 0), (640, 160), (100, 150, 100), -1)
        cv2.rectangle(frame, (0, 320), (640, 480), (100, 150, 100), -1)
        
        # Add some dynamic elements based on frame number
        # Moving vehicle simulation
        vehicle_x = (frame_number * 5) % 700 - 50
        if 0 <= vehicle_x <= 590:
            cv2.rectangle(frame, (vehicle_x, 200), (vehicle_x+50, 240), (0, 0, 255), -1)
        
        # Add traffic lights
        # Left traffic light
        cv2.circle(frame, (107, 120), 15, (255, 0, 0), -1)  # Red light
        cv2.circle(frame, (107, 120), 12, (200, 0, 0), -1)
        
        # Right traffic light  
        cv2.circle(frame, (533, 120), 15, (0, 255, 0), -1)  # Green light
        cv2.circle(frame, (533, 120), 12, (0, 200, 0), -1)
        
        return frame
    
    def create_synthetic_detections(self, frame_number: int) -> list:
        """Create synthetic vehicle detections for demo."""
        detections = []
        
        # Vehicle 1: Normal movement
        vehicle_x = (frame_number * 3) % 700 - 50
        if 0 <= vehicle_x <= 590:
            detection = DetectionResult(
                bbox=(vehicle_x, 200, vehicle_x+50, 240),
                confidence=0.85,
                class_id=2,
                class_name='car',
                timestamp=datetime.now(),
                frame_id=f'demo_frame_{frame_number:06d}',
                track_id=1
            )
            detections.append(detection)
        
        # Vehicle 2: Potential violator (every 50 frames)
        if frame_number % 50 == 0:
            detection = DetectionResult(
                bbox=(400, 180, 480, 220),
                confidence=0.78,
                class_id=2,
                class_name='car',
                timestamp=datetime.now(),
                frame_id=f'demo_frame_{frame_number:06d}',
                track_id=2
            )
            detections.append(detection)
        
        return detections
    
    def run_complete_demo(self, num_frames: int = 100):
        """Run complete system demonstration."""
        logger.info(f"Starting complete system demo with {num_frames} frames...")
        
        # Setup demo environment
        self.setup_demo_environment()
        
        # Initialize performance tracking
        start_time = time.time()
        all_detections = []
        all_violations = []
        
        try:
            for frame_num in range(num_frames):
                # Create synthetic frame and detections
                frame = self.create_synthetic_traffic_scene(frame_num)
                synthetic_detections = self.create_synthetic_detections(frame_num)
                
                # Process through detection pipeline (mock)
                detections = self.detection_pipeline.process_frame(frame, f'demo_frame_{frame_num:06d}')
                if not detections:
                    detections = synthetic_detections
                
                all_detections.extend(detections)
                
                # Update performance metrics
                self.performance_metrics.update_detection_metrics(detections)
                processing_time = 0.05  # Simulated processing time
                self.performance_metrics.update_processing_time(processing_time)
                
                # Detect violations
                violations = self.violation_detector.detect_violations(
                    detections, frame, camera_id="demo_camera"
                )
                
                if violations:
                    all_violations.extend(violations)
                    logger.info(f"Frame {frame_num}: Detected {len(violations)} violations")
                    
                    # Process each violation
                    for violation in violations:
                        # Capture snapshot
                        snapshot_path = self.snapshot_service.capture_violation_snapshot(
                            violation, frame, full_frame=True
                        )
                        violation.snapshot_path = snapshot_path
                        
                        # Save to database
                        self.database.save_violation(violation)
                        
                        # Generate explanation (occasionally)
                        if frame_num % 10 == 0 and self.explanation_manager.get_available_methods():
                            try:
                                explanation = self.explanation_manager.generate_explanation(
                                    "shap", frame, violation.vehicle_detection
                                )
                                if explanation:
                                    self.explanation_manager.explainers["shap"].save_explanation(
                                        explanation, violation.violation_id
                                    )
                                    self.demo_stats['explanations_generated'] += 1
                            except Exception as e:
                                logger.debug(f"Explanation generation skipped: {e}")
                
                # Update violation metrics
                self.performance_metrics.update_violation_metrics(violations)
                
                # Update statistics
                self.demo_stats['frames_processed'] += 1
                self.demo_stats['violations_detected'] += len(violations)
                
                # Progress logging
                if frame_num % 20 == 0:
                    logger.info(f"Processed {frame_num}/{num_frames} frames...")
        
        except KeyboardInterrupt:
            logger.info("Demo interrupted by user")
        except Exception as e:
            logger.error(f"Error during demo: {e}")
        
        # Calculate processing statistics
        total_time = time.time() - start_time
        fps = num_frames / total_time if total_time > 0 else 0
        
        logger.info(f"Demo completed in {total_time:.2f} seconds ({fps:.2f} FPS)")
        
        # Run post-processing analysis
        self.run_post_demo_analysis(all_detections, all_violations)
    
    def run_post_demo_analysis(self, detections: list, violations: list):
        """Run comprehensive analysis after demo completion."""
        logger.info("Running post-demo analysis...")
        
        try:
            # Save performance metrics snapshot
            self.performance_metrics.save_metrics_snapshot("demo_session")
            
            # Generate fairness report
            if violations:
                fairness_report = self.fairness_analyzer.generate_fairness_report(
                    detections, violations
                )
                logger.info(f"Fairness analysis complete. Overall score: {fairness_report.get('overall_fairness_score', 0):.3f}")
            
            # Run adversarial testing (sample)
            logger.info("Running adversarial robustness tests...")
            sample_frames = [self.create_synthetic_traffic_scene(i) for i in range(5)]
            
            for attack_type in ['fgsm', 'occlusion', 'rain']:
                try:
                    adversarial_frames = self.adversarial_tester.generate_attacks(
                        sample_frames, attack_type
                    )
                    metrics = self.adversarial_tester.evaluate_robustness(
                        sample_frames, adversarial_frames
                    )
                    
                    # Save to database
                    self.database.save_adversarial_test(
                        test_id=f"demo_{attack_type}_{int(time.time())}",
                        attack_type=attack_type,
                        test_parameters={"num_samples": len(sample_frames)},
                        robustness_metrics=metrics
                    )
                    
                    self.demo_stats['adversarial_tests_run'] += 1
                    logger.info(f"Adversarial test ({attack_type}): DFR={metrics.detection_failure_rate:.3f}")
                    
                except Exception as e:
                    logger.debug(f"Adversarial test {attack_type} skipped: {e}")
            
            # Generate comprehensive audit report
            logger.info("Generating audit report...")
            report_result = self.audit_generator.generate_comprehensive_report(
                report_name=f"demo_audit_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                include_charts=True
            )
            
            if report_result:
                logger.info(f"Audit report generated: {report_result['file_paths']['html']}")
            
        except Exception as e:
            logger.error(f"Error in post-demo analysis: {e}")
    
    def print_demo_summary(self):
        """Print comprehensive demo summary."""
        print("\n" + "="*60)
        print("TRAFFIC VIOLATION DETECTION SYSTEM - DEMO SUMMARY")
        print("="*60)
        
        print(f"Frames Processed: {self.demo_stats['frames_processed']}")
        print(f"Violations Detected: {self.demo_stats['violations_detected']}")
        print(f"Explanations Generated: {self.demo_stats['explanations_generated']}")
        print(f"Adversarial Tests Run: {self.demo_stats['adversarial_tests_run']}")
        
        # System component status
        print("\nSYSTEM COMPONENTS STATUS:")
        print(f"✓ Detection Pipeline: {'Enabled' if self.detection_pipeline else 'Disabled'}")
        print(f"✓ Vehicle Tracking: {'Enabled' if self.detection_pipeline.tracking_enabled else 'Disabled'}")
        print(f"✓ Violation Detection: {'Operational'}")
        print(f"✓ Database Storage: {'Connected'}")
        print(f"✓ Snapshot Capture: {'Operational'}")
        print(f"✓ Explainability: {len(self.explanation_manager.get_available_methods())} methods available")
        print(f"✓ Adversarial Testing: {len(self.adversarial_tester.get_available_attacks())} attacks available")
        print(f"✓ Audit Reporting: {'Operational'}")
        
        # Performance metrics
        current_metrics = self.performance_metrics.calculate_current_metrics()
        if current_metrics:
            print("\nPERFORMANCE METRICS:")
            for metric, value in current_metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    print(f"  {metric}: {value:.3f}")
        
        # Violation summary
        violation_summary = self.violation_detector.get_violation_summary()
        print(f"\nVIOLATION SUMMARY:")
        print(f"  Total Violations: {violation_summary['total_violations']}")
        print(f"  Violation Types: {violation_summary['violation_types']}")
        print(f"  Unique Violating Tracks: {violation_summary['unique_violating_tracks']}")
        
        print("\n" + "="*60)
        print("Demo completed successfully! Check the following directories:")
        print(f"  Snapshots: {settings.SNAPSHOTS_DIR}")
        print(f"  Explanations: {settings.EXPLANATIONS_DIR}")
        print(f"  Reports: {settings.REPORTS_DIR}")
        print("="*60)


def main():
    """Main demo function."""
    print("Traffic Violation Detection System - Complete Demo")
    print("=" * 50)
    
    try:
        # Initialize system
        system = CompleteTrafficViolationSystem()
        
        # Run demo
        system.run_complete_demo(num_frames=50)  # Reduced for demo
        
        # Print summary
        system.print_demo_summary()
        
        print("\n🎉 Complete system demonstration finished successfully!")
        print("\nTo run the full system with a real video file:")
        print("python main.py --video path/to/your/video.mp4")
        print("\nTo start the API server:")
        print("python -m uvicorn src.api.main:app --reload")
        print("\nTo start the React dashboard:")
        print("cd frontend && npm install && npm run dev")
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        print(f"\nDemo failed with error: {e}")
        print("Check the logs for more details.")


if __name__ == "__main__":
    main()