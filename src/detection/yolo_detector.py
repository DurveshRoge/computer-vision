"""
YOLOv8 vehicle detection implementation.
"""
import os
import logging
from datetime import datetime
from typing import List, Optional
import numpy as np
import cv2
from ultralytics import YOLO

from src.interfaces.base_interfaces import IVehicleDetector
from src.models.data_models import DetectionResult


logger = logging.getLogger(__name__)


class YOLOv8Detector(IVehicleDetector):
    """YOLOv8-based vehicle detector."""
    
    # Vehicle class IDs in COCO dataset
    VEHICLE_CLASSES = {
        2: 'car',
        3: 'motorcycle', 
        5: 'bus',
        7: 'truck'
    }
    
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """Initialize YOLOv8 detector.
        
        Args:
            model_path: Path to YOLOv8 model file
            confidence_threshold: Minimum confidence for detections
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model: Optional[YOLO] = None
        self.device = "cuda" if self._check_cuda() else "cpu"
        logger.info(f"YOLOv8Detector initialized with device: {self.device}")
    
    def _check_cuda(self) -> bool:
        """Check if CUDA is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def load_model(self, model_path: str) -> bool:
        """Load YOLOv8 model.
        
        Args:
            model_path: Path to model file
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            self.model_path = model_path
            self.model = YOLO(model_path)
            
            # Move model to appropriate device
            if hasattr(self.model.model, 'to'):
                self.model.model.to(self.device)
            
            logger.info(f"YOLOv8 model loaded successfully from {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load YOLOv8 model: {e}")
            return False
    
    def detect_vehicles(self, frame: np.ndarray) -> List[DetectionResult]:
        """Detect vehicles in a frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            List of DetectionResult objects
        """
        if self.model is None:
            if not self.load_model(self.model_path):
                logger.error("Model not loaded and failed to load")
                return []
        
        try:
            # Run inference
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            
            detections = []
            frame_id = f"frame_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            timestamp = datetime.now()
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract box data
                        xyxy = box.xyxy[0].cpu().numpy()  # x1, y1, x2, y2
                        conf = float(box.conf[0].cpu().numpy())
                        cls = int(box.cls[0].cpu().numpy())
                        
                        # Filter for vehicle classes only
                        if cls in self.VEHICLE_CLASSES:
                            detection = DetectionResult(
                                bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                                confidence=conf,
                                class_id=cls,
                                class_name=self.VEHICLE_CLASSES[cls],
                                timestamp=timestamp,
                                frame_id=frame_id
                            )
                            detections.append(detection)
            
            logger.debug(f"Detected {len(detections)} vehicles in frame")
            return detections
            
        except Exception as e:
            logger.error(f"Error during vehicle detection: {e}")
            return []
    
    def get_confidence_threshold(self) -> float:
        """Get current confidence threshold."""
        return self.confidence_threshold
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """Set confidence threshold.
        
        Args:
            threshold: New confidence threshold (0.0 to 1.0)
        """
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Threshold must be between 0 and 1, got {threshold}")
        
        self.confidence_threshold = threshold
        logger.info(f"Confidence threshold set to {threshold}")
    
    def visualize_detections(self, frame: np.ndarray, detections: List[DetectionResult]) -> np.ndarray:
        """Visualize detections on frame.
        
        Args:
            frame: Input frame
            detections: List of detections to visualize
            
        Returns:
            Frame with visualized detections
        """
        vis_frame = frame.copy()
        
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            
            # Draw bounding box
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{detection.class_name}: {detection.confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(vis_frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(vis_frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return vis_frame
    
    def get_model_info(self) -> dict:
        """Get model information.
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            return {"status": "not_loaded"}
        
        return {
            "status": "loaded",
            "model_path": self.model_path,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "supported_classes": list(self.VEHICLE_CLASSES.values())
        }