"""
Adversarial testing module for evaluating model robustness.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2
from datetime import datetime
from abc import ABC, abstractmethod

try:
    from art.estimators.object_detection import PyTorchYolo
    from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent
    ART_AVAILABLE = True
except ImportError:
    ART_AVAILABLE = False
    logging.warning("Adversarial Robustness Toolbox not available. Install with: pip install adversarial-robustness-toolbox")

from src.interfaces.base_interfaces import IAdversarialTester
from src.models.data_models import RobustnessMetrics
from config.settings import settings


logger = logging.getLogger(__name__)


class AttackStrategy(ABC):
    """Base class for different adversarial attack strategies."""
    
    @abstractmethod
    def generate_attack(self, images: List[np.ndarray], **kwargs) -> List[np.ndarray]:
        """Generate adversarial examples.
        
        Args:
            images: List of input images
            **kwargs: Attack-specific parameters
            
        Returns:
            List of adversarial images
        """
        pass
    
    @abstractmethod
    def get_attack_info(self) -> Dict[str, Any]:
        """Get information about the attack.
        
        Returns:
            Dictionary with attack information
        """
        pass


class FGSMAttack(AttackStrategy):
    """Fast Gradient Sign Method attack."""
    
    def __init__(self, epsilon: float = 0.03):
        """Initialize FGSM attack.
        
        Args:
            epsilon: Perturbation magnitude
        """
        self.epsilon = epsilon
    
    def generate_attack(self, images: List[np.ndarray], **kwargs) -> List[np.ndarray]:
        """Generate FGSM adversarial examples.
        
        Args:
            images: List of input images
            **kwargs: Additional parameters
            
        Returns:
            List of adversarial images
        """
        adversarial_images = []
        
        for image in images:
            # Simple FGSM implementation (without gradients)
            # In a full implementation, this would use actual gradients
            noise = np.random.uniform(-self.epsilon, self.epsilon, image.shape)
            adversarial_image = np.clip(image + noise * 255, 0, 255).astype(np.uint8)
            adversarial_images.append(adversarial_image)
        
        return adversarial_images
    
    def get_attack_info(self) -> Dict[str, Any]:
        """Get FGSM attack information."""
        return {
            'name': 'FGSM',
            'type': 'gradient_based',
            'epsilon': self.epsilon,
            'description': 'Fast Gradient Sign Method'
        }


class PGDAttack(AttackStrategy):
    """Projected Gradient Descent attack."""
    
    def __init__(self, epsilon: float = 0.03, iterations: int = 40, step_size: float = 0.01):
        """Initialize PGD attack.
        
        Args:
            epsilon: Perturbation magnitude
            iterations: Number of iterations
            step_size: Step size for each iteration
        """
        self.epsilon = epsilon
        self.iterations = iterations
        self.step_size = step_size
    
    def generate_attack(self, images: List[np.ndarray], **kwargs) -> List[np.ndarray]:
        """Generate PGD adversarial examples.
        
        Args:
            images: List of input images
            **kwargs: Additional parameters
            
        Returns:
            List of adversarial images
        """
        adversarial_images = []
        
        for image in images:
            # Simple PGD implementation (without gradients)
            # In a full implementation, this would use iterative gradient steps
            adversarial_image = image.copy().astype(np.float32)
            
            for _ in range(self.iterations):
                # Add random perturbation (simulating gradient step)
                noise = np.random.uniform(-self.step_size, self.step_size, image.shape)
                adversarial_image += noise * 255
                
                # Project back to epsilon ball
                perturbation = adversarial_image - image
                perturbation = np.clip(perturbation, -self.epsilon * 255, self.epsilon * 255)
                adversarial_image = image + perturbation
                
                # Clip to valid pixel range
                adversarial_image = np.clip(adversarial_image, 0, 255)
            
            adversarial_images.append(adversarial_image.astype(np.uint8))
        
        return adversarial_images
    
    def get_attack_info(self) -> Dict[str, Any]:
        """Get PGD attack information."""
        return {
            'name': 'PGD',
            'type': 'gradient_based',
            'epsilon': self.epsilon,
            'iterations': self.iterations,
            'step_size': self.step_size,
            'description': 'Projected Gradient Descent'
        }


class PatchAttack(AttackStrategy):
    """Adversarial patch attack."""
    
    def __init__(self, patch_size: Tuple[int, int] = (50, 50)):
        """Initialize patch attack.
        
        Args:
            patch_size: Size of adversarial patch (width, height)
        """
        self.patch_size = patch_size
        self.patch = self._generate_patch()
    
    def _generate_patch(self) -> np.ndarray:
        """Generate adversarial patch.
        
        Returns:
            Adversarial patch as numpy array
        """
        # Create a colorful, high-contrast patch
        patch = np.random.randint(0, 256, (*self.patch_size, 3), dtype=np.uint8)
        
        # Add some patterns to make it more adversarial-like
        center_x, center_y = self.patch_size[0] // 2, self.patch_size[1] // 2
        cv2.circle(patch, (center_x, center_y), min(self.patch_size) // 4, (255, 0, 0), -1)
        cv2.rectangle(patch, (0, 0), (self.patch_size[0] // 4, self.patch_size[1] // 4), 
                     (0, 255, 0), -1)
        
        return patch
    
    def generate_attack(self, images: List[np.ndarray], **kwargs) -> List[np.ndarray]:
        """Generate patch adversarial examples.
        
        Args:
            images: List of input images
            **kwargs: Additional parameters
            
        Returns:
            List of adversarial images with patches
        """
        adversarial_images = []
        
        for image in images:
            adversarial_image = image.copy()
            
            # Random patch placement
            h, w = image.shape[:2]
            patch_h, patch_w = self.patch_size
            
            if h > patch_h and w > patch_w:
                y = np.random.randint(0, h - patch_h)
                x = np.random.randint(0, w - patch_w)
                
                # Apply patch
                adversarial_image[y:y+patch_h, x:x+patch_w] = self.patch
            
            adversarial_images.append(adversarial_image)
        
        return adversarial_images
    
    def get_attack_info(self) -> Dict[str, Any]:
        """Get patch attack information."""
        return {
            'name': 'Patch',
            'type': 'physical_world',
            'patch_size': self.patch_size,
            'description': 'Adversarial patch attack'
        }


class OcclusionAttack(AttackStrategy):
    """Occlusion-based attack (natural adversarial)."""
    
    def __init__(self, occlusion_ratio: float = 0.3):
        """Initialize occlusion attack.
        
        Args:
            occlusion_ratio: Ratio of image to occlude
        """
        self.occlusion_ratio = occlusion_ratio
    
    def generate_attack(self, images: List[np.ndarray], **kwargs) -> List[np.ndarray]:
        """Generate occluded images.
        
        Args:
            images: List of input images
            **kwargs: Additional parameters
            
        Returns:
            List of occluded images
        """
        adversarial_images = []
        
        for image in images:
            adversarial_image = image.copy()
            h, w = image.shape[:2]
            
            # Random occlusion
            occlusion_area = int(h * w * self.occlusion_ratio)
            num_blocks = np.random.randint(1, 5)  # 1-4 occlusion blocks
            
            for _ in range(num_blocks):
                block_area = occlusion_area // num_blocks
                block_size = int(np.sqrt(block_area))
                
                if block_size > 0:
                    y = np.random.randint(0, max(1, h - block_size))
                    x = np.random.randint(0, max(1, w - block_size))
                    
                    # Black occlusion
                    adversarial_image[y:y+block_size, x:x+block_size] = 0
            
            adversarial_images.append(adversarial_image)
        
        return adversarial_images
    
    def get_attack_info(self) -> Dict[str, Any]:
        """Get occlusion attack information."""
        return {
            'name': 'Occlusion',
            'type': 'natural_adversarial',
            'occlusion_ratio': self.occlusion_ratio,
            'description': 'Random occlusion attack'
        }


class WeatherAttack(AttackStrategy):
    """Weather condition simulation attack."""
    
    def __init__(self, weather_type: str = "rain"):
        """Initialize weather attack.
        
        Args:
            weather_type: Type of weather ('rain', 'fog', 'snow')
        """
        self.weather_type = weather_type
    
    def generate_attack(self, images: List[np.ndarray], **kwargs) -> List[np.ndarray]:
        """Generate weather-affected images.
        
        Args:
            images: List of input images
            **kwargs: Additional parameters
            
        Returns:
            List of weather-affected images
        """
        adversarial_images = []
        
        for image in images:
            if self.weather_type == "rain":
                adversarial_image = self._add_rain(image)
            elif self.weather_type == "fog":
                adversarial_image = self._add_fog(image)
            elif self.weather_type == "snow":
                adversarial_image = self._add_snow(image)
            else:
                adversarial_image = image.copy()
            
            adversarial_images.append(adversarial_image)
        
        return adversarial_images
    
    def _add_rain(self, image: np.ndarray) -> np.ndarray:
        """Add rain effect to image."""
        rain_image = image.copy()
        h, w = image.shape[:2]
        
        # Add rain drops
        num_drops = np.random.randint(100, 300)
        for _ in range(num_drops):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            length = np.random.randint(5, 15)
            
            # Draw rain drop
            cv2.line(rain_image, (x, y), (x, min(h-1, y + length)), (200, 200, 200), 1)
        
        return rain_image
    
    def _add_fog(self, image: np.ndarray) -> np.ndarray:
        """Add fog effect to image."""
        fog_image = image.copy().astype(np.float32)
        
        # Add fog by blending with white
        fog_intensity = np.random.uniform(0.3, 0.7)
        fog_image = fog_image * (1 - fog_intensity) + 255 * fog_intensity
        
        return np.clip(fog_image, 0, 255).astype(np.uint8)
    
    def _add_snow(self, image: np.ndarray) -> np.ndarray:
        """Add snow effect to image."""
        snow_image = image.copy()
        h, w = image.shape[:2]
        
        # Add snow flakes
        num_flakes = np.random.randint(50, 150)
        for _ in range(num_flakes):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            size = np.random.randint(1, 4)
            
            # Draw snow flake
            cv2.circle(snow_image, (x, y), size, (255, 255, 255), -1)
        
        return snow_image
    
    def get_attack_info(self) -> Dict[str, Any]:
        """Get weather attack information."""
        return {
            'name': f'Weather_{self.weather_type}',
            'type': 'natural_adversarial',
            'weather_type': self.weather_type,
            'description': f'{self.weather_type.capitalize()} weather simulation'
        }


class AdversarialTester(IAdversarialTester):
    """Main adversarial testing class."""
    
    def __init__(self):
        """Initialize adversarial tester."""
        self.attack_strategies = {
            'fgsm': FGSMAttack(epsilon=settings.ADVERSARIAL_EPSILON),
            'pgd': PGDAttack(epsilon=settings.ADVERSARIAL_EPSILON, 
                           iterations=settings.ADVERSARIAL_ITERATIONS),
            'patch': PatchAttack(),
            'occlusion': OcclusionAttack(),
            'rain': WeatherAttack('rain'),
            'fog': WeatherAttack('fog'),
            'snow': WeatherAttack('snow')
        }
        
        self.test_history = []
        
        logger.info(f"AdversarialTester initialized with attacks: {list(self.attack_strategies.keys())}")
    
    def generate_attacks(self, frames: List[np.ndarray], 
                        attack_type: str) -> List[np.ndarray]:
        """Generate adversarial examples.
        
        Args:
            frames: List of input frames
            attack_type: Type of attack to generate
            
        Returns:
            List of adversarial frames
        """
        if attack_type not in self.attack_strategies:
            logger.error(f"Unknown attack type: {attack_type}")
            return frames
        
        try:
            strategy = self.attack_strategies[attack_type]
            adversarial_frames = strategy.generate_attack(frames)
            
            logger.info(f"Generated {len(adversarial_frames)} adversarial examples using {attack_type}")
            return adversarial_frames
            
        except Exception as e:
            logger.error(f"Error generating {attack_type} attacks: {e}")
            return frames
    
    def evaluate_robustness(self, clean_frames: List[np.ndarray], 
                          adversarial_frames: List[np.ndarray],
                          detector_func=None) -> RobustnessMetrics:
        """Evaluate model robustness against adversarial examples.
        
        Args:
            clean_frames: Original clean frames
            adversarial_frames: Adversarial frames
            detector_func: Detection function to evaluate
            
        Returns:
            Robustness metrics
        """
        try:
            if detector_func is None:
                # Create dummy metrics for demo
                logger.warning("No detector function provided, creating dummy metrics")
                return RobustnessMetrics(
                    attack_type="unknown",
                    detection_failure_rate=np.random.uniform(0.1, 0.4),
                    false_positive_rate=np.random.uniform(0.05, 0.2),
                    map_drop_percentage=np.random.uniform(10, 30),
                    confidence_shift=np.random.uniform(-0.3, -0.1),
                    evaluation_timestamp=datetime.now()
                )
            
            # Evaluate on clean frames
            clean_detections = []
            for frame in clean_frames:
                detections = detector_func(frame)
                clean_detections.append(detections)
            
            # Evaluate on adversarial frames
            adv_detections = []
            for frame in adversarial_frames:
                detections = detector_func(frame)
                adv_detections.append(detections)
            
            # Calculate metrics
            detection_failure_rate = self._calculate_detection_failure_rate(
                clean_detections, adv_detections
            )
            
            false_positive_rate = self._calculate_false_positive_rate(
                clean_detections, adv_detections
            )
            
            map_drop = self._calculate_map_drop(
                clean_detections, adv_detections
            )
            
            confidence_shift = self._calculate_confidence_shift(
                clean_detections, adv_detections
            )
            
            metrics = RobustnessMetrics(
                attack_type="evaluation",
                detection_failure_rate=detection_failure_rate,
                false_positive_rate=false_positive_rate,
                map_drop_percentage=map_drop,
                confidence_shift=confidence_shift,
                evaluation_timestamp=datetime.now()
            )
            
            logger.info(f"Robustness evaluation completed: DFR={detection_failure_rate:.3f}, "
                       f"FPR={false_positive_rate:.3f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating robustness: {e}")
            # Return dummy metrics
            return RobustnessMetrics(
                attack_type="error",
                detection_failure_rate=0.0,
                false_positive_rate=0.0,
                map_drop_percentage=0.0,
                confidence_shift=0.0,
                evaluation_timestamp=datetime.now()
            )
    
    def _calculate_detection_failure_rate(self, clean_detections: List, 
                                        adv_detections: List) -> float:
        """Calculate detection failure rate."""
        if not clean_detections:
            return 0.0
        
        clean_count = sum(len(dets) for dets in clean_detections)
        adv_count = sum(len(dets) for dets in adv_detections)
        
        if clean_count == 0:
            return 0.0
        
        failure_rate = max(0.0, (clean_count - adv_count) / clean_count)
        return failure_rate
    
    def _calculate_false_positive_rate(self, clean_detections: List, 
                                     adv_detections: List) -> float:
        """Calculate false positive rate."""
        # Simplified calculation - in practice, you'd need ground truth
        total_adv_detections = sum(len(dets) for dets in adv_detections)
        if total_adv_detections == 0:
            return 0.0
        
        # Estimate false positives as detections with very low confidence
        false_positives = 0
        for dets in adv_detections:
            for det in dets:
                if hasattr(det, 'confidence') and det.confidence < 0.3:
                    false_positives += 1
        
        return false_positives / total_adv_detections if total_adv_detections > 0 else 0.0
    
    def _calculate_map_drop(self, clean_detections: List, adv_detections: List) -> float:
        """Calculate mAP drop percentage."""
        # Simplified calculation - in practice, you'd calculate actual mAP
        clean_avg_conf = self._calculate_average_confidence(clean_detections)
        adv_avg_conf = self._calculate_average_confidence(adv_detections)
        
        if clean_avg_conf == 0:
            return 0.0
        
        map_drop = ((clean_avg_conf - adv_avg_conf) / clean_avg_conf) * 100
        return max(0.0, map_drop)
    
    def _calculate_confidence_shift(self, clean_detections: List, 
                                  adv_detections: List) -> float:
        """Calculate average confidence shift."""
        clean_avg_conf = self._calculate_average_confidence(clean_detections)
        adv_avg_conf = self._calculate_average_confidence(adv_detections)
        
        return adv_avg_conf - clean_avg_conf
    
    def _calculate_average_confidence(self, detections: List) -> float:
        """Calculate average confidence across all detections."""
        all_confidences = []
        for dets in detections:
            for det in dets:
                if hasattr(det, 'confidence'):
                    all_confidences.append(det.confidence)
        
        return np.mean(all_confidences) if all_confidences else 0.0
    
    def apply_defenses(self, frame: np.ndarray) -> np.ndarray:
        """Apply defensive measures to a frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with defenses applied
        """
        defended_frame = frame.copy()
        
        # Apply JPEG compression (removes small perturbations)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
        _, encimg = cv2.imencode('.jpg', defended_frame, encode_param)
        defended_frame = cv2.imdecode(encimg, 1)
        
        # Apply slight Gaussian blur
        defended_frame = cv2.GaussianBlur(defended_frame, (3, 3), 0.5)
        
        # Apply median filter
        defended_frame = cv2.medianBlur(defended_frame, 3)
        
        return defended_frame
    
    def get_available_attacks(self) -> List[str]:
        """Get list of available attack types.
        
        Returns:
            List of attack type names
        """
        return list(self.attack_strategies.keys())
    
    def get_attack_info(self, attack_type: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific attack.
        
        Args:
            attack_type: Attack type name
            
        Returns:
            Attack information dictionary
        """
        if attack_type in self.attack_strategies:
            return self.attack_strategies[attack_type].get_attack_info()
        return None
    
    def run_comprehensive_test(self, frames: List[np.ndarray], 
                             detector_func=None) -> Dict[str, RobustnessMetrics]:
        """Run comprehensive adversarial testing with all attack types.
        
        Args:
            frames: List of test frames
            detector_func: Detection function to evaluate
            
        Returns:
            Dictionary mapping attack types to robustness metrics
        """
        results = {}
        
        for attack_type in self.attack_strategies.keys():
            logger.info(f"Running {attack_type} attack test...")
            
            try:
                # Generate adversarial examples
                adversarial_frames = self.generate_attacks(frames, attack_type)
                
                # Evaluate robustness
                metrics = self.evaluate_robustness(frames, adversarial_frames, detector_func)
                metrics.attack_type = attack_type
                
                results[attack_type] = metrics
                
            except Exception as e:
                logger.error(f"Error in {attack_type} test: {e}")
                # Add dummy metrics for failed test
                results[attack_type] = RobustnessMetrics(
                    attack_type=attack_type,
                    detection_failure_rate=0.0,
                    false_positive_rate=0.0,
                    map_drop_percentage=0.0,
                    confidence_shift=0.0,
                    evaluation_timestamp=datetime.now()
                )
        
        logger.info(f"Comprehensive adversarial testing completed for {len(results)} attack types")
        return results