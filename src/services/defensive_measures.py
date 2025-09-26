"""
Defensive measures for improving adversarial robustness of the detection system.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2
from abc import ABC, abstractmethod
from enum import Enum

from src.models.data_models import DetectionResult


logger = logging.getLogger(__name__)


class DefenseType(Enum):
    """Types of defensive measures."""
    PREPROCESSING = "preprocessing"
    ENSEMBLE = "ensemble"
    DETECTION = "detection"
    POSTPROCESSING = "postprocessing"


class DefensiveStrategy(ABC):
    """Base class for defensive strategies."""
    
    @abstractmethod
    def apply_defense(self, frame: np.ndarray, **kwargs) -> np.ndarray:
        """Apply defensive measure to input frame.
        
        Args:
            frame: Input frame
            **kwargs: Additional parameters
            
        Returns:
            Defended frame
        """
        pass
    
    @abstractmethod
    def get_defense_info(self) -> Dict[str, Any]:
        """Get information about the defense.
        
        Returns:
            Dictionary with defense information
        """
        pass


class JPEGCompressionDefense(DefensiveStrategy):
    """JPEG compression defense to remove small perturbations."""
    
    def __init__(self, quality: int = 85):
        """Initialize JPEG compression defense.
        
        Args:
            quality: JPEG compression quality (0-100)
        """
        self.quality = quality
    
    def apply_defense(self, frame: np.ndarray, **kwargs) -> np.ndarray:
        """Apply JPEG compression defense.
        
        Args:
            frame: Input frame
            **kwargs: Additional parameters
            
        Returns:
            Compressed and decompressed frame
        """
        try:
            # Encode frame as JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
            _, encoded_img = cv2.imencode('.jpg', frame, encode_param)
            
            # Decode back to numpy array
            defended_frame = cv2.imdecode(encoded_img, cv2.IMREAD_COLOR)
            
            return defended_frame if defended_frame is not None else frame
            
        except Exception as e:
            logger.error(f"Error in JPEG compression defense: {e}")
            return frame
    
    def get_defense_info(self) -> Dict[str, Any]:
        """Get JPEG compression defense information."""
        return {
            'name': 'JPEG Compression',
            'type': DefenseType.PREPROCESSING.value,
            'quality': self.quality,
            'description': 'Removes small adversarial perturbations through lossy compression'
        }


class GaussianBlurDefense(DefensiveStrategy):
    """Gaussian blur defense to smooth adversarial perturbations."""
    
    def __init__(self, kernel_size: int = 3, sigma: float = 0.5):
        """Initialize Gaussian blur defense.
        
        Args:
            kernel_size: Size of Gaussian kernel (must be odd)
            sigma: Standard deviation for Gaussian kernel
        """
        self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        self.sigma = sigma
    
    def apply_defense(self, frame: np.ndarray, **kwargs) -> np.ndarray:
        """Apply Gaussian blur defense.
        
        Args:
            frame: Input frame
            **kwargs: Additional parameters
            
        Returns:
            Blurred frame
        """
        try:
            defended_frame = cv2.GaussianBlur(frame, (self.kernel_size, self.kernel_size), self.sigma)
            return defended_frame
            
        except Exception as e:
            logger.error(f"Error in Gaussian blur defense: {e}")
            return frame
    
    def get_defense_info(self) -> Dict[str, Any]:
        """Get Gaussian blur defense information."""
        return {
            'name': 'Gaussian Blur',
            'type': DefenseType.PREPROCESSING.value,
            'kernel_size': self.kernel_size,
            'sigma': self.sigma,
            'description': 'Smooths adversarial perturbations using Gaussian blur'
        }


class MedianFilterDefense(DefensiveStrategy):
    """Median filter defense to remove noise and small perturbations."""
    
    def __init__(self, kernel_size: int = 3):
        """Initialize median filter defense.
        
        Args:
            kernel_size: Size of median filter kernel (must be odd)
        """
        self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    
    def apply_defense(self, frame: np.ndarray, **kwargs) -> np.ndarray:
        """Apply median filter defense.
        
        Args:
            frame: Input frame
            **kwargs: Additional parameters
            
        Returns:
            Filtered frame
        """
        try:
            defended_frame = cv2.medianBlur(frame, self.kernel_size)
            return defended_frame
            
        except Exception as e:
            logger.error(f"Error in median filter defense: {e}")
            return frame
    
    def get_defense_info(self) -> Dict[str, Any]:
        """Get median filter defense information."""
        return {
            'name': 'Median Filter',
            'type': DefenseType.PREPROCESSING.value,
            'kernel_size': self.kernel_size,
            'description': 'Removes noise and small perturbations using median filtering'
        }


class ResizeDefense(DefensiveStrategy):
    """Resize defense to disrupt spatial adversarial patterns."""
    
    def __init__(self, scale_factor: float = 0.9):
        """Initialize resize defense.
        
        Args:
            scale_factor: Factor to scale image (then resize back)
        """
        self.scale_factor = scale_factor
    
    def apply_defense(self, frame: np.ndarray, **kwargs) -> np.ndarray:
        """Apply resize defense.
        
        Args:
            frame: Input frame
            **kwargs: Additional parameters
            
        Returns:
            Resized frame
        """
        try:
            original_shape = frame.shape[:2]
            
            # Resize down
            new_height = int(original_shape[0] * self.scale_factor)
            new_width = int(original_shape[1] * self.scale_factor)
            resized_down = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
            
            # Resize back up
            defended_frame = cv2.resize(resized_down, (original_shape[1], original_shape[0]), 
                                      interpolation=cv2.INTER_LINEAR)
            
            return defended_frame
            
        except Exception as e:
            logger.error(f"Error in resize defense: {e}")
            return frame
    
    def get_defense_info(self) -> Dict[str, Any]:
        """Get resize defense information."""
        return {
            'name': 'Resize Defense',
            'type': DefenseType.PREPROCESSING.value,
            'scale_factor': self.scale_factor,
            'description': 'Disrupts spatial adversarial patterns through resizing'
        }


class BitDepthReductionDefense(DefensiveStrategy):
    """Bit depth reduction defense to quantize pixel values."""
    
    def __init__(self, bits: int = 6):
        """Initialize bit depth reduction defense.
        
        Args:
            bits: Number of bits to keep (1-8)
        """
        self.bits = max(1, min(8, bits))
        self.quantization_levels = 2 ** self.bits
    
    def apply_defense(self, frame: np.ndarray, **kwargs) -> np.ndarray:
        """Apply bit depth reduction defense.
        
        Args:
            frame: Input frame
            **kwargs: Additional parameters
            
        Returns:
            Quantized frame
        """
        try:
            # Quantize pixel values
            quantized = np.round(frame * (self.quantization_levels - 1) / 255.0)
            defended_frame = (quantized * 255.0 / (self.quantization_levels - 1)).astype(np.uint8)
            
            return defended_frame
            
        except Exception as e:
            logger.error(f"Error in bit depth reduction defense: {e}")
            return frame
    
    def get_defense_info(self) -> Dict[str, Any]:
        """Get bit depth reduction defense information."""
        return {
            'name': 'Bit Depth Reduction',
            'type': DefenseType.PREPROCESSING.value,
            'bits': self.bits,
            'quantization_levels': self.quantization_levels,
            'description': 'Quantizes pixel values to reduce adversarial perturbations'
        }


class RandomNoiseDefense(DefensiveStrategy):
    """Random noise defense to mask adversarial perturbations."""
    
    def __init__(self, noise_std: float = 5.0):
        """Initialize random noise defense.
        
        Args:
            noise_std: Standard deviation of Gaussian noise
        """
        self.noise_std = noise_std
    
    def apply_defense(self, frame: np.ndarray, **kwargs) -> np.ndarray:
        """Apply random noise defense.
        
        Args:
            frame: Input frame
            **kwargs: Additional parameters
            
        Returns:
            Noisy frame
        """
        try:
            # Generate Gaussian noise
            noise = np.random.normal(0, self.noise_std, frame.shape).astype(np.float32)
            
            # Add noise and clip to valid range
            defended_frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            
            return defended_frame
            
        except Exception as e:
            logger.error(f"Error in random noise defense: {e}")
            return frame
    
    def get_defense_info(self) -> Dict[str, Any]:
        """Get random noise defense information."""
        return {
            'name': 'Random Noise',
            'type': DefenseType.PREPROCESSING.value,
            'noise_std': self.noise_std,
            'description': 'Adds random noise to mask adversarial perturbations'
        }


class EnsembleDetectionDefense:
    """Ensemble detection defense using multiple models or configurations."""
    
    def __init__(self, detectors: List[Any] = None):
        """Initialize ensemble detection defense.
        
        Args:
            detectors: List of detector instances
        """
        self.detectors = detectors or []
        self.voting_strategy = "majority"  # majority, average, max
    
    def detect_with_ensemble(self, frame: np.ndarray) -> List[DetectionResult]:
        """Perform detection using ensemble of detectors.
        
        Args:
            frame: Input frame
            
        Returns:
            Ensemble detection results
        """
        if not self.detectors:
            logger.warning("No detectors available for ensemble")
            return []
        
        try:
            all_detections = []
            
            # Get detections from each detector
            for detector in self.detectors:
                try:
                    detections = detector.detect_vehicles(frame)
                    all_detections.append(detections)
                except Exception as e:
                    logger.error(f"Error in ensemble detector: {e}")
                    continue
            
            if not all_detections:
                return []
            
            # Apply voting strategy
            if self.voting_strategy == "majority":
                return self._majority_voting(all_detections)
            elif self.voting_strategy == "average":
                return self._average_voting(all_detections)
            else:
                return self._max_voting(all_detections)
                
        except Exception as e:
            logger.error(f"Error in ensemble detection: {e}")
            return []
    
    def _majority_voting(self, all_detections: List[List[DetectionResult]]) -> List[DetectionResult]:
        """Apply majority voting to ensemble detections."""
        # Simplified majority voting - in practice, would need more sophisticated NMS
        if not all_detections:
            return []
        
        # For simplicity, return detections from the first detector
        # In a full implementation, would cluster similar detections and vote
        return all_detections[0] if all_detections else []
    
    def _average_voting(self, all_detections: List[List[DetectionResult]]) -> List[DetectionResult]:
        """Apply average voting to ensemble detections."""
        # Simplified - return first detector's results
        return all_detections[0] if all_detections else []
    
    def _max_voting(self, all_detections: List[List[DetectionResult]]) -> List[DetectionResult]:
        """Apply max voting to ensemble detections."""
        # Return detections with highest confidence
        best_detections = []
        max_confidence = 0
        
        for detections in all_detections:
            if detections:
                avg_confidence = sum(d.confidence for d in detections) / len(detections)
                if avg_confidence > max_confidence:
                    max_confidence = avg_confidence
                    best_detections = detections
        
        return best_detections
    
    def get_defense_info(self) -> Dict[str, Any]:
        """Get ensemble defense information."""
        return {
            'name': 'Ensemble Detection',
            'type': DefenseType.ENSEMBLE.value,
            'num_detectors': len(self.detectors),
            'voting_strategy': self.voting_strategy,
            'description': 'Uses multiple detectors with voting for robustness'
        }


class AdversarialDetectionDefense:
    """Defense that detects adversarial examples."""
    
    def __init__(self, threshold: float = 0.1):
        """Initialize adversarial detection defense.
        
        Args:
            threshold: Threshold for adversarial detection
        """
        self.threshold = threshold
        self.baseline_stats = None
    
    def set_baseline(self, clean_frames: List[np.ndarray]):
        """Set baseline statistics from clean frames.
        
        Args:
            clean_frames: List of clean frames for baseline
        """
        try:
            # Calculate baseline statistics
            pixel_means = []
            pixel_stds = []
            
            for frame in clean_frames:
                pixel_means.append(np.mean(frame))
                pixel_stds.append(np.std(frame))
            
            self.baseline_stats = {
                'mean_pixel_mean': np.mean(pixel_means),
                'std_pixel_mean': np.std(pixel_means),
                'mean_pixel_std': np.mean(pixel_stds),
                'std_pixel_std': np.std(pixel_stds)
            }
            
            logger.info("Baseline statistics set for adversarial detection")
            
        except Exception as e:
            logger.error(f"Error setting baseline: {e}")
    
    def detect_adversarial(self, frame: np.ndarray) -> Tuple[bool, float]:
        """Detect if frame is adversarial.
        
        Args:
            frame: Input frame to test
            
        Returns:
            Tuple of (is_adversarial, anomaly_score)
        """
        if self.baseline_stats is None:
            logger.warning("No baseline set for adversarial detection")
            return False, 0.0
        
        try:
            # Calculate frame statistics
            frame_mean = np.mean(frame)
            frame_std = np.std(frame)
            
            # Calculate anomaly scores
            mean_anomaly = abs(frame_mean - self.baseline_stats['mean_pixel_mean']) / \
                          (self.baseline_stats['std_pixel_mean'] + 1e-8)
            
            std_anomaly = abs(frame_std - self.baseline_stats['mean_pixel_std']) / \
                         (self.baseline_stats['std_pixel_std'] + 1e-8)
            
            # Combined anomaly score
            anomaly_score = (mean_anomaly + std_anomaly) / 2
            
            is_adversarial = anomaly_score > self.threshold
            
            return is_adversarial, anomaly_score
            
        except Exception as e:
            logger.error(f"Error in adversarial detection: {e}")
            return False, 0.0
    
    def get_defense_info(self) -> Dict[str, Any]:
        """Get adversarial detection defense information."""
        return {
            'name': 'Adversarial Detection',
            'type': DefenseType.DETECTION.value,
            'threshold': self.threshold,
            'baseline_set': self.baseline_stats is not None,
            'description': 'Detects adversarial examples using statistical analysis'
        }


class DefenseManager:
    """Manager for coordinating multiple defensive measures."""
    
    def __init__(self):
        """Initialize defense manager."""
        self.preprocessing_defenses = []
        self.ensemble_defense = None
        self.detection_defense = None
        self.enabled = True
        
        # Initialize default defenses
        self._setup_default_defenses()
        
        logger.info("DefenseManager initialized")
    
    def _setup_default_defenses(self):
        """Set up default defensive measures."""
        # Add preprocessing defenses
        self.preprocessing_defenses = [
            JPEGCompressionDefense(quality=85),
            GaussianBlurDefense(kernel_size=3, sigma=0.5),
            MedianFilterDefense(kernel_size=3)
        ]
        
        # Initialize detection defense
        self.detection_defense = AdversarialDetectionDefense(threshold=0.1)
    
    def add_preprocessing_defense(self, defense: DefensiveStrategy):
        """Add a preprocessing defense.
        
        Args:
            defense: Defensive strategy to add
        """
        self.preprocessing_defenses.append(defense)
        logger.info(f"Added preprocessing defense: {defense.get_defense_info()['name']}")
    
    def set_ensemble_defense(self, ensemble_defense: EnsembleDetectionDefense):
        """Set ensemble detection defense.
        
        Args:
            ensemble_defense: Ensemble defense to use
        """
        self.ensemble_defense = ensemble_defense
        logger.info("Ensemble defense configured")
    
    def apply_preprocessing_defenses(self, frame: np.ndarray) -> np.ndarray:
        """Apply all preprocessing defenses to frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Defended frame
        """
        if not self.enabled:
            return frame
        
        defended_frame = frame.copy()
        
        for defense in self.preprocessing_defenses:
            try:
                defended_frame = defense.apply_defense(defended_frame)
            except Exception as e:
                logger.error(f"Error applying defense {defense.get_defense_info()['name']}: {e}")
                continue
        
        return defended_frame
    
    def detect_with_defenses(self, frame: np.ndarray, detector=None) -> Tuple[List[DetectionResult], Dict[str, Any]]:
        """Perform detection with defensive measures.
        
        Args:
            frame: Input frame
            detector: Primary detector to use
            
        Returns:
            Tuple of (detections, defense_info)
        """
        defense_info = {
            'preprocessing_applied': False,
            'adversarial_detected': False,
            'ensemble_used': False,
            'anomaly_score': 0.0
        }
        
        if not self.enabled:
            if detector:
                detections = detector.detect_vehicles(frame)
            else:
                detections = []
            return detections, defense_info
        
        try:
            # Apply preprocessing defenses
            defended_frame = self.apply_preprocessing_defenses(frame)
            defense_info['preprocessing_applied'] = True
            
            # Check for adversarial examples
            if self.detection_defense:
                is_adversarial, anomaly_score = self.detection_defense.detect_adversarial(defended_frame)
                defense_info['adversarial_detected'] = is_adversarial
                defense_info['anomaly_score'] = anomaly_score
                
                if is_adversarial:
                    logger.warning(f"Adversarial input detected (score: {anomaly_score:.3f})")
            
            # Perform detection
            if self.ensemble_defense:
                detections = self.ensemble_defense.detect_with_ensemble(defended_frame)
                defense_info['ensemble_used'] = True
            elif detector:
                detections = detector.detect_vehicles(defended_frame)
            else:
                detections = []
            
            return detections, defense_info
            
        except Exception as e:
            logger.error(f"Error in defensive detection: {e}")
            # Fallback to basic detection
            if detector:
                detections = detector.detect_vehicles(frame)
            else:
                detections = []
            return detections, defense_info
    
    def get_defense_summary(self) -> Dict[str, Any]:
        """Get summary of all configured defenses.
        
        Returns:
            Dictionary with defense summary
        """
        summary = {
            'enabled': self.enabled,
            'preprocessing_defenses': [d.get_defense_info() for d in self.preprocessing_defenses],
            'ensemble_defense': self.ensemble_defense.get_defense_info() if self.ensemble_defense else None,
            'detection_defense': self.detection_defense.get_defense_info() if self.detection_defense else None
        }
        
        return summary
    
    def enable_defenses(self):
        """Enable all defensive measures."""
        self.enabled = True
        logger.info("Defensive measures enabled")
    
    def disable_defenses(self):
        """Disable all defensive measures."""
        self.enabled = False
        logger.info("Defensive measures disabled")
    
    def configure_defenses(self, config: Dict[str, Any]):
        """Configure defenses based on configuration.
        
        Args:
            config: Configuration dictionary
        """
        try:
            if 'enabled' in config:
                self.enabled = config['enabled']
            
            if 'jpeg_quality' in config:
                # Update JPEG compression quality
                for defense in self.preprocessing_defenses:
                    if isinstance(defense, JPEGCompressionDefense):
                        defense.quality = config['jpeg_quality']
            
            if 'blur_sigma' in config:
                # Update Gaussian blur sigma
                for defense in self.preprocessing_defenses:
                    if isinstance(defense, GaussianBlurDefense):
                        defense.sigma = config['blur_sigma']
            
            if 'detection_threshold' in config and self.detection_defense:
                self.detection_defense.threshold = config['detection_threshold']
            
            logger.info("Defense configuration updated")
            
        except Exception as e:
            logger.error(f"Error configuring defenses: {e}")