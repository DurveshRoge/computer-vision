"""
Main application entry point for traffic violation detection system.
"""
import os
import sys
import logging
import argparse
from pathlib import Path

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
from src.models.data_models import LaneConfiguration, ViolationEvent
from config.settings import settings
import numpy as np
import cv2


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TrafficViolationDetector:
    """Main traffic violation detection application."""
    
    def __init__(self):
        """Initialize the traffic violation detector."""
        self.detection_pipeline = DetectionTrackingPipeline()
        self.video_processor = VideoFileProcessor()
        self.batch_processor = BatchProcessor()
        self.lane_manager = LaneManager()
        self.traffic_rules = TrafficRuleEngine(self.lane_manager)
        self.violation_detector = ViolationDetector(
            self.lane_manager, 
            self.traffic_rules, 
            self.detection_pipeline.tracker if self.detection_pipeline.tracking_enabled else None
        )
        self.snapshot_service = SnapshotCaptureService()
        self.database = DatabaseManager()
        self.explanation_manager = ExplanationManager()
        self.adversarial_tester = AdversarialTester()
        
        # Create output directories
        os.makedirs(settings.SNAPSHOTS_DIR, exist_ok=True)
        os.makedirs(settings.EXPLANATIONS_DIR, exist_ok=True)
        os.makedirs(settings.REPORTS_DIR, exist_ok=True)
        
        logger.info("Traffic Violation Detector initialized with all services")
    
    def setup_demo_lanes(self, frame_shape: tuple):
        """Set up demo lane configuration for testing.
        
        Args:
            frame_shape: Shape of video frames as (height, width)
        """
        height, width = frame_shape
        
        # Create simple lane masks for demo
        # Lane 1: Left side, northbound
        lane1_mask = np.zeros((height, width), dtype=np.uint8)
        lane1_points = np.array([
            [0, height//2], [width//3, height//2], 
            [width//3, 0], [0, 0]
        ], dtype=np.int32)
        cv2.fillPoly(lane1_mask, [lane1_points], 255)
        
        lane1_config = LaneConfiguration(
            lane_id="lane_1_north",
            lane_mask=lane1_mask,
            allowed_directions=["north", "northeast"],
            traffic_light_position=(width//6, height//4)
        )
        
        # Lane 2: Right side, southbound
        lane2_mask = np.zeros((height, width), dtype=np.uint8)
        lane2_points = np.array([
            [2*width//3, 0], [width, 0], 
            [width, height//2], [2*width//3, height//2]
        ], dtype=np.int32)
        cv2.fillPoly(lane2_mask, [lane2_points], 255)
        
        lane2_config = LaneConfiguration(
            lane_id="lane_2_south",
            lane_mask=lane2_mask,
            allowed_directions=["south", "southeast"],
            traffic_light_position=(5*width//6, height//4)
        )
        
        # Add lanes to manager
        self.lane_manager.add_lane(lane1_config)
        self.lane_manager.add_lane(lane2_config)
        
        logger.info("Demo lanes configured")
    
    def process_video_file(self, video_path: str, output_path: str = None, 
                          show_visualization: bool = True):
        """Process a single video file for violations.
        
        Args:
            video_path: Path to input video file
            output_path: Path for output video (optional)
            show_visualization: Whether to show real-time visualization
        """
        if not os.path.exists(video_path):
            logger.error(f"Video file not found: {video_path}")
            return
        
        # Validate video file
        validation_result = self.batch_processor.validate_video_file(video_path)
        if not validation_result["valid"]:
            logger.error(f"Invalid video file: {validation_result['error']}")
            return
        
        logger.info(f"Processing video: {video_path}")
        logger.info(f"Video info: {validation_result['info']}")
        
        # Connect to video
        if not self.video_processor.connect_stream(video_path):
            logger.error("Failed to connect to video stream")
            return
        
        # Set up demo lanes based on first frame
        first_frame = self.video_processor.get_next_frame()
        if first_frame is not None:
            self.setup_demo_lanes(first_frame.shape[:2])
            # Reset video to beginning
            self.video_processor.disconnect_stream()
            self.video_processor.connect_stream(video_path)
        
        # Initialize video writer if output path specified
        video_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = self.video_processor.original_fps or 30
            frame_size = (settings.FRAME_WIDTH, settings.FRAME_HEIGHT)
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        
        violations_detected = []
        frame_count = 0
        
        try:
            while True:
                frame = self.video_processor.get_next_frame()
                if frame is None:
                    break
                
                frame_count += 1
                
                # Process frame through detection pipeline
                detections = self.detection_pipeline.process_frame(frame)
                
                # Check for violations using the violation detector
                frame_violations = self.violation_detector.detect_violations(
                    detections, frame, camera_id="main_camera"
                )
                violations_detected.extend(frame_violations)
                
                # Save violations to database and capture snapshots
                for violation in frame_violations:
                    # Capture snapshot
                    snapshot_path = self.snapshot_service.capture_violation_snapshot(
                        violation, frame, full_frame=True
                    )
                    violation.snapshot_path = snapshot_path
                    
                    # Save to database
                    self.database.save_violation(violation)
                    
                    # Generate explanation (optional)
                    if self.explanation_manager.get_available_methods():
                        explanation = self.explanation_manager.generate_explanation(
                            "shap", frame, violation.vehicle_detection
                        )
                        if explanation:
                            self.explanation_manager.explainers["shap"].save_explanation(
                                explanation, violation.violation_id
                            )
                
                # Create visualization
                if show_visualization or output_path:
                    vis_frame = self._create_visualization(frame, detections, frame_violations)
                    
                    if show_visualization:
                        cv2.imshow('Traffic Violation Detection', vis_frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    
                    if video_writer:
                        video_writer.write(vis_frame)
                
                # Log progress
                if frame_count % 30 == 0:  # Every 30 frames
                    progress = self.video_processor.get_progress()
                    logger.info(f"Processed {frame_count} frames ({progress:.1f}%)")
        
        finally:
            self.video_processor.disconnect_stream()
            if video_writer:
                video_writer.release()
            if show_visualization:
                cv2.destroyAllWindows()
        
        # Report results
        logger.info(f"Processing complete. Processed {frame_count} frames")
        logger.info(f"Violations detected: {len(violations_detected)}")
        
        # Print violation summary
        violation_types = {}
        for violation in violations_detected:
            vtype = violation.get('violation_type', 'unknown')
            violation_types[vtype] = violation_types.get(vtype, 0) + 1
        
        for vtype, count in violation_types.items():
            logger.info(f"  {vtype}: {count}")
        
        return violations_detected
    
    def _check_violations(self, detections, frame):
        """Check detections for traffic violations.
        
        Args:
            detections: List of detection results
            frame: Current frame
            
        Returns:
            List of detected violations
        """
        violations = []
        
        for detection in detections:
            if detection.track_id is None:
                continue  # Skip untracked detections
            
            # Get lane for detection
            lane_id = self.lane_manager.get_lane_for_bbox(detection.bbox)
            if lane_id is None:
                continue  # Detection not in any lane
            
            # Get vehicle direction from tracker
            track_info = self.detection_pipeline.get_track_info(detection.track_id)
            if track_info is None:
                continue
            
            vehicle_direction = track_info.get('direction')
            
            # Check for wrong-way violation
            if vehicle_direction:
                wrong_way_violation = self.traffic_rules.check_wrong_way_violation(
                    detection, vehicle_direction, lane_id
                )
                if wrong_way_violation:
                    violations.append(wrong_way_violation)
            
            # For demo purposes, simulate red light detection
            # In a real system, this would use actual traffic light detection
            if lane_id == "lane_1_north" and detection.bbox[1] < frame.shape[0] // 3:
                # Simulate red light violation for vehicles in upper part of northbound lane
                from src.services.traffic_rules import TrafficLightState
                red_light_violation = self.traffic_rules.check_red_light_violation(
                    detection, TrafficLightState.RED, lane_id
                )
                if red_light_violation:
                    violations.append(red_light_violation)
        
        return violations
    
    def _create_visualization(self, frame, detections, violations):
        """Create visualization frame with detections and violations.
        
        Args:
            frame: Original frame
            detections: Detection results
            violations: Violation information
            
        Returns:
            Visualization frame
        """
        # Start with lane visualization
        vis_frame = self.lane_manager.visualize_lanes(frame)
        
        # Add detection and tracking visualization
        vis_frame = self.detection_pipeline.visualize_detections_and_tracks(
            vis_frame, detections
        )
        
        # Add violation visualization
        vis_frame = self.violation_detector.visualize_violations(vis_frame, violations)
        
        # Add statistics overlay
        stats = self.detection_pipeline.get_pipeline_stats()
        y_offset = 30
        cv2.putText(vis_frame, f"Frames: {stats.get('frames_processed', 0)}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        cv2.putText(vis_frame, f"Active Tracks: {stats.get('active_tracks', 0)}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        cv2.putText(vis_frame, f"Violations: {len(violations)}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        return vis_frame


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Traffic Violation Detection System')
    parser.add_argument('--video', '-v', type=str, required=True,
                       help='Path to input video file')
    parser.add_argument('--output', '-o', type=str,
                       help='Path for output video file')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable real-time display')
    parser.add_argument('--confidence', '-c', type=float, default=0.5,
                       help='Detection confidence threshold')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = TrafficViolationDetector()
    
    # Update confidence threshold if specified
    if args.confidence != 0.5:
        detector.detection_pipeline.update_confidence_threshold(args.confidence)
    
    # Process video
    violations = detector.process_video_file(
        video_path=args.video,
        output_path=args.output,
        show_visualization=not args.no_display
    )
    
    logger.info("Processing complete!")


if __name__ == "__main__":
    main()