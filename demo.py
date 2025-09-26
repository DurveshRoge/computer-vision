"""
Demo script for traffic violation detection system.
This script demonstrates the key features without requiring a real video file.
"""
import sys
import logging
import numpy as np
import cv2
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.services.detection_pipeline import DetectionTrackingPipeline
from src.services.traffic_rules import LaneManager, TrafficRuleEngine
from src.models.data_models import LaneConfiguration, DetectionResult
from datetime import datetime


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_synthetic_frame(width=640, height=480):
    """Create a synthetic traffic scene frame."""
    # Create a simple road scene
    frame = np.ones((height, width, 3), dtype=np.uint8) * 50  # Dark gray background
    
    # Draw road
    cv2.rectangle(frame, (0, height//3), (width, 2*height//3), (80, 80, 80), -1)
    
    # Draw lane dividers
    for x in range(0, width, 40):
        cv2.rectangle(frame, (x, height//2-2), (x+20, height//2+2), (255, 255, 255), -1)
    
    # Draw some buildings/background
    cv2.rectangle(frame, (0, 0), (width, height//3), (100, 150, 100), -1)  # Green area
    cv2.rectangle(frame, (0, 2*height//3), (width, height), (100, 150, 100), -1)  # Green area
    
    return frame


def create_synthetic_detections():
    """Create synthetic vehicle detections for demo."""
    detections = []
    
    # Car 1: Moving normally in correct lane
    detections.append(DetectionResult(
        bbox=(100, 200, 180, 280),
        confidence=0.85,
        class_id=2,
        class_name='car',
        timestamp=datetime.now(),
        frame_id='demo_frame_001',
        track_id=1
    ))
    
    # Car 2: Wrong-way driver
    detections.append(DetectionResult(
        bbox=(400, 180, 480, 260),
        confidence=0.78,
        class_name='car',
        class_id=2,
        timestamp=datetime.now(),
        frame_id='demo_frame_001',
        track_id=2
    ))
    
    # Truck: Normal movement
    detections.append(DetectionResult(
        bbox=(250, 220, 350, 300),
        confidence=0.92,
        class_id=7,
        class_name='truck',
        timestamp=datetime.now(),
        frame_id='demo_frame_001',
        track_id=3
    ))
    
    return detections


def demo_detection_pipeline():
    """Demonstrate the detection pipeline."""
    logger.info("=== Detection Pipeline Demo ===")
    
    try:
        # Initialize pipeline (will work even without DeepSORT)
        pipeline = DetectionTrackingPipeline()
        
        # Create synthetic frame
        frame = create_synthetic_frame()
        
        # Mock the detector to return synthetic detections
        synthetic_detections = create_synthetic_detections()
        pipeline.detector.detect_vehicles = lambda x: synthetic_detections
        
        # Process frame
        results = pipeline.process_frame(frame)
        
        logger.info(f"Processed frame with {len(results)} detections")
        for detection in results:
            logger.info(f"  - {detection.class_name} (confidence: {detection.confidence:.2f}, "
                       f"track_id: {detection.track_id})")
        
        # Get pipeline stats
        stats = pipeline.get_pipeline_stats()
        logger.info(f"Pipeline stats: {stats}")
        
    except Exception as e:
        logger.error(f"Detection pipeline demo failed: {e}")


def demo_lane_management():
    """Demonstrate lane management and traffic rules."""
    logger.info("=== Lane Management Demo ===")
    
    # Create lane manager
    lane_manager = LaneManager()
    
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
        lane_id="lane_1_north",
        lane_mask=lane1_mask,
        allowed_directions=["north", "northeast"]
    )
    
    # Lane 2: Right side, southbound  
    lane2_mask = np.zeros(frame_shape, dtype=np.uint8)
    lane2_points = np.array([
        [2*width//3, 0], [width, 0], 
        [width, height//2], [2*width//3, height//2]
    ], dtype=np.int32)
    cv2.fillPoly(lane2_mask, [lane2_points], 255)
    
    lane2_config = LaneConfiguration(
        lane_id="lane_2_south",
        lane_mask=lane2_mask,
        allowed_directions=["south", "southeast"]
    )
    
    # Add lanes
    lane_manager.add_lane(lane1_config)
    lane_manager.add_lane(lane2_config)
    
    logger.info("Created 2 demo lanes")
    
    # Test position detection
    test_positions = [
        (100, 100),  # Should be in lane_1_north
        (500, 100),  # Should be in lane_2_south
        (320, 300),  # Should be outside lanes
    ]
    
    for x, y in test_positions:
        lane_id = lane_manager.get_lane_for_position(x, y)
        logger.info(f"Position ({x}, {y}) is in lane: {lane_id}")
    
    # Test traffic rules
    traffic_rules = TrafficRuleEngine(lane_manager)
    
    # Create test detection
    test_detection = DetectionResult(
        bbox=(100, 100, 180, 180),
        confidence=0.8,
        class_id=2,
        class_name='car',
        timestamp=datetime.now(),
        frame_id='test_frame'
    )
    
    # Test wrong-way violation
    violation = traffic_rules.check_wrong_way_violation(
        test_detection, "south", "lane_1_north"  # Going south in northbound lane
    )
    
    if violation:
        logger.info(f"Wrong-way violation detected: {violation['violation_type']}")
    else:
        logger.info("No wrong-way violation detected")
    
    # Get rule stats
    rule_stats = traffic_rules.get_rule_stats()
    logger.info(f"Traffic rule stats: {rule_stats}")


def demo_data_models():
    """Demonstrate data model validation."""
    logger.info("=== Data Models Demo ===")
    
    try:
        # Valid detection
        detection = DetectionResult(
            bbox=(100, 100, 200, 200),
            confidence=0.85,
            class_id=2,
            class_name='car',
            timestamp=datetime.now(),
            frame_id='demo_frame'
        )
        logger.info(f"Created valid detection: {detection.class_name} with confidence {detection.confidence}")
        
        # Test invalid detection (should raise ValueError)
        try:
            invalid_detection = DetectionResult(
                bbox=(100, 100, 200, 200),
                confidence=1.5,  # Invalid confidence > 1
                class_id=2,
                class_name='car',
                timestamp=datetime.now(),
                frame_id='demo_frame'
            )
        except ValueError as e:
            logger.info(f"Correctly caught invalid detection: {e}")
        
    except Exception as e:
        logger.error(f"Data models demo failed: {e}")


def demo_visualization():
    """Demonstrate visualization capabilities."""
    logger.info("=== Visualization Demo ===")
    
    try:
        # Create synthetic scene
        frame = create_synthetic_frame()
        detections = create_synthetic_detections()
        
        # Create lane manager with demo lanes
        lane_manager = LaneManager()
        frame_shape = frame.shape[:2]
        height, width = frame_shape
        
        # Simple lane setup
        lane_mask = np.zeros(frame_shape, dtype=np.uint8)
        lane_mask[height//3:2*height//3, :] = 255  # Road area
        
        lane_config = LaneConfiguration(
            lane_id="main_road",
            lane_mask=lane_mask,
            allowed_directions=["east", "west"]
        )
        lane_manager.add_lane(lane_config)
        
        # Create visualizations
        lane_vis = lane_manager.visualize_lanes(frame)
        
        # Mock detection pipeline for visualization
        pipeline = DetectionTrackingPipeline()
        detection_vis = pipeline.visualize_detections_and_tracks(lane_vis, detections)
        
        logger.info("Created visualization frames")
        logger.info(f"Original frame shape: {frame.shape}")
        logger.info(f"Visualization frame shape: {detection_vis.shape}")
        
        # Save demo image if OpenCV is available
        try:
            cv2.imwrite("demo_visualization.jpg", detection_vis)
            logger.info("Saved demo visualization to demo_visualization.jpg")
        except:
            logger.info("Could not save visualization image")
        
    except Exception as e:
        logger.error(f"Visualization demo failed: {e}")


def main():
    """Run all demos."""
    logger.info("Starting Traffic Violation Detection System Demo")
    logger.info("=" * 50)
    
    # Run individual demos
    demo_data_models()
    print()
    
    demo_lane_management()
    print()
    
    demo_detection_pipeline()
    print()
    
    demo_visualization()
    print()
    
    logger.info("=" * 50)
    logger.info("Demo completed successfully!")
    logger.info("\nTo run the full system with a video file, use:")
    logger.info("python main.py --video path/to/your/video.mp4")
    logger.info("\nFor more options, use:")
    logger.info("python main.py --help")


if __name__ == "__main__":
    main()