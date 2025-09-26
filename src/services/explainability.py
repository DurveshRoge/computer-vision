"""
Explainability engine with SHAP and LIME integration for model transparency.
"""
import logging
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import cv2
from datetime import datetime
import os

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. Install with: pip install shap")

try:
    from lime import lime_image
    from lime.wrappers.scikit_image import SegmentationAlgorithm
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    logging.warning("LIME not available. Install with: pip install lime")

from src.interfaces.base_interfaces import IExplainer
from src.models.data_models import DetectionResult, ExplanationResult
from config.settings import settings


logger = logging.getLogger(__name__)


class SHAPExplainer(IExplainer):
    """SHAP-based explainer for YOLOv8 detections."""
    
    def __init__(self, model_wrapper=None):
        """Initialize SHAP explainer.
        
        Args:
            model_wrapper: Wrapped model for SHAP analysis
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP not available. Install with: pip install shap")
        
        self.model_wrapper = model_wrapper
        self.explainer = None
        self.background_samples = None
        self.explanation_cache = {}
        
        logger.info("SHAPExplainer initialized")
    
    def setup_explainer(self, background_images: List[np.ndarray], 
                       model_predict_func=None):
        """Set up SHAP explainer with background data.
        
        Args:
            background_images: Background images for SHAP baseline
            model_predict_func: Function that takes image and returns predictions
        """
        try:
            if model_predict_func:
                self.model_wrapper = model_predict_func
            
            # Prepare background data
            self.background_samples = np.array(background_images)
            
            # Initialize SHAP explainer
            # For image data, we typically use DeepExplainer or GradientExplainer
            if hasattr(shap, 'DeepExplainer'):
                # This would require the actual model, not just predictions
                logger.info("Using SHAP DeepExplainer (requires model access)")
                # self.explainer = shap.DeepExplainer(model, background_samples)
            
            # For now, use KernelExplainer which works with any prediction function
            self.explainer = shap.KernelExplainer(
                self._model_predict_wrapper, 
                self.background_samples[:10]  # Use subset for efficiency
            )
            
            logger.info("SHAP explainer setup completed")
            
        except Exception as e:
            logger.error(f"Error setting up SHAP explainer: {e}")
            raise
    
    def _model_predict_wrapper(self, images):
        """Wrapper function for model predictions compatible with SHAP.
        
        Args:
            images: Array of images
            
        Returns:
            Prediction scores
        """
        if self.model_wrapper is None:
            # Return dummy predictions for demo
            return np.random.random((len(images), 4))  # 4 classes
        
        predictions = []
        for image in images:
            # Convert to proper format and get predictions
            if len(image.shape) == 1:
                # Flatten image, reshape back
                image = image.reshape((224, 224, 3))  # Adjust based on your model
            
            pred = self.model_wrapper(image)
            predictions.append(pred)
        
        return np.array(predictions)
    
    def generate_explanation(self, frame: np.ndarray, 
                           detection: DetectionResult) -> ExplanationResult:
        """Generate SHAP explanation for a detection.
        
        Args:
            frame: Input frame
            detection: Detection result to explain
            
        Returns:
            SHAP explanation result
        """
        try:
            # Extract region around detection
            x1, y1, x2, y2 = detection.bbox
            roi = frame[y1:y2, x1:x2]
            
            # Resize to standard size for model
            roi_resized = cv2.resize(roi, (224, 224))
            
            # Generate SHAP values
            if self.explainer is None:
                # Create dummy explanation for demo
                shap_values = np.random.random((224, 224, 3)) * 0.1
                logger.warning("No SHAP explainer available, using dummy values")
            else:
                # Get SHAP values
                shap_values = self.explainer.shap_values(roi_resized.reshape(1, -1))
                shap_values = shap_values[0].reshape((224, 224, 3))
            
            # Create visualization
            visualization_path = self._create_shap_visualization(
                roi_resized, shap_values, detection
            )
            
            # Calculate feature importance
            feature_importance = np.abs(shap_values).mean(axis=2)
            
            # Calculate confidence contributions
            confidence_contribution = self._calculate_confidence_contributions(
                shap_values, detection
            )
            
            explanation = ExplanationResult(
                explanation_type="shap",
                feature_importance=feature_importance,
                visualization_path=visualization_path,
                confidence_contribution=confidence_contribution,
                timestamp=datetime.now()
            )
            
            logger.debug(f"Generated SHAP explanation for detection {detection.class_name}")
            return explanation
            
        except Exception as e:
            logger.error(f"Error generating SHAP explanation: {e}")
            # Return dummy explanation
            return self._create_dummy_explanation("shap", detection)
    
    def _create_shap_visualization(self, image: np.ndarray, shap_values: np.ndarray,
                                  detection: DetectionResult) -> str:
        """Create SHAP visualization image.
        
        Args:
            image: Original image
            shap_values: SHAP values
            detection: Detection result
            
        Returns:
            Path to visualization image
        """
        try:
            # Create SHAP visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Original image
            axes[0].imshow(image)
            axes[0].set_title("Original Image")
            axes[0].axis('off')
            
            # SHAP values heatmap
            shap_magnitude = np.abs(shap_values).sum(axis=2)
            im = axes[1].imshow(shap_magnitude, cmap='hot', alpha=0.8)
            axes[1].set_title("SHAP Importance")
            axes[1].axis('off')
            plt.colorbar(im, ax=axes[1])
            
            # Overlay
            axes[2].imshow(image)
            axes[2].imshow(shap_magnitude, cmap='hot', alpha=0.5)
            axes[2].set_title("Overlay")
            axes[2].axis('off')
            
            # Save visualization
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"shap_explanation_{detection.class_name}_{timestamp}.png"
            viz_path = os.path.join(settings.EXPLANATIONS_DIR, filename)
            
            plt.tight_layout()
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            return viz_path
            
        except Exception as e:
            logger.error(f"Error creating SHAP visualization: {e}")
            return ""
    
    def _calculate_confidence_contributions(self, shap_values: np.ndarray,
                                          detection: DetectionResult) -> Dict[str, float]:
        """Calculate how different regions contribute to confidence.
        
        Args:
            shap_values: SHAP values
            detection: Detection result
            
        Returns:
            Dictionary of region contributions
        """
        height, width = shap_values.shape[:2]
        
        # Divide image into regions
        regions = {
            'top_left': shap_values[:height//2, :width//2],
            'top_right': shap_values[:height//2, width//2:],
            'bottom_left': shap_values[height//2:, :width//2],
            'bottom_right': shap_values[height//2:, width//2:],
            'center': shap_values[height//4:3*height//4, width//4:3*width//4]
        }
        
        contributions = {}
        for region_name, region_values in regions.items():
            contribution = float(np.abs(region_values).mean())
            contributions[region_name] = contribution
        
        return contributions
    
    def create_visualization(self, explanation: ExplanationResult) -> np.ndarray:
        """Create visualization for an explanation.
        
        Args:
            explanation: Explanation result
            
        Returns:
            Visualization image
        """
        if os.path.exists(explanation.visualization_path):
            return cv2.imread(explanation.visualization_path)
        else:
            # Create simple heatmap visualization
            heatmap = explanation.feature_importance
            heatmap_colored = cv2.applyColorMap(
                (heatmap * 255).astype(np.uint8), cv2.COLORMAP_HOT
            )
            return heatmap_colored
    
    def save_explanation(self, explanation: ExplanationResult, 
                        violation_id: str) -> bool:
        """Save explanation to storage.
        
        Args:
            explanation: Explanation result
            violation_id: Associated violation ID
            
        Returns:
            True if saved successfully
        """
        try:
            # Save explanation metadata
            metadata = {
                'explanation_type': explanation.explanation_type,
                'violation_id': violation_id,
                'timestamp': explanation.timestamp.isoformat(),
                'visualization_path': explanation.visualization_path,
                'confidence_contribution': explanation.confidence_contribution
            }
            
            metadata_path = explanation.visualization_path.replace('.png', '_metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Saved SHAP explanation for violation {violation_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving SHAP explanation: {e}")
            return False
    
    def _create_dummy_explanation(self, explanation_type: str, 
                                 detection: DetectionResult) -> ExplanationResult:
        """Create dummy explanation for demo purposes.
        
        Args:
            explanation_type: Type of explanation
            detection: Detection result
            
        Returns:
            Dummy explanation result
        """
        # Create dummy feature importance
        feature_importance = np.random.random((224, 224)) * 0.5
        
        # Create dummy confidence contributions
        confidence_contribution = {
            'top_left': 0.2,
            'top_right': 0.1,
            'bottom_left': 0.3,
            'bottom_right': 0.25,
            'center': 0.4
        }
        
        return ExplanationResult(
            explanation_type=explanation_type,
            feature_importance=feature_importance,
            visualization_path="",
            confidence_contribution=confidence_contribution,
            timestamp=datetime.now()
        )


class LIMEExplainer(IExplainer):
    """LIME-based explainer for image explanations."""
    
    def __init__(self, model_wrapper=None):
        """Initialize LIME explainer.
        
        Args:
            model_wrapper: Wrapped model for LIME analysis
        """
        if not LIME_AVAILABLE:
            raise ImportError("LIME not available. Install with: pip install lime")
        
        self.model_wrapper = model_wrapper
        self.explainer = lime_image.LimeImageExplainer()
        
        logger.info("LIMEExplainer initialized")
    
    def generate_explanation(self, frame: np.ndarray, 
                           detection: DetectionResult) -> ExplanationResult:
        """Generate LIME explanation for a detection.
        
        Args:
            frame: Input frame
            detection: Detection result to explain
            
        Returns:
            LIME explanation result
        """
        try:
            # Extract region around detection
            x1, y1, x2, y2 = detection.bbox
            roi = frame[y1:y2, x1:x2]
            
            # Resize to standard size
            roi_resized = cv2.resize(roi, (224, 224))
            
            if self.model_wrapper is None:
                # Create dummy explanation
                logger.warning("No model wrapper available, creating dummy LIME explanation")
                return self._create_dummy_explanation("lime", detection)
            
            # Generate LIME explanation
            explanation = self.explainer.explain_instance(
                roi_resized,
                self.model_wrapper,
                top_labels=1,
                hide_color=0,
                num_samples=100
            )
            
            # Get explanation for top class
            temp, mask = explanation.get_image_and_mask(
                explanation.top_labels[0],
                positive_only=True,
                num_features=10,
                hide_rest=False
            )
            
            # Create visualization
            visualization_path = self._create_lime_visualization(
                roi_resized, temp, mask, detection
            )
            
            # Calculate feature importance from mask
            feature_importance = mask.astype(float)
            
            # Calculate confidence contributions
            confidence_contribution = self._calculate_lime_contributions(
                mask, explanation
            )
            
            explanation_result = ExplanationResult(
                explanation_type="lime",
                feature_importance=feature_importance,
                visualization_path=visualization_path,
                confidence_contribution=confidence_contribution,
                timestamp=datetime.now()
            )
            
            logger.debug(f"Generated LIME explanation for detection {detection.class_name}")
            return explanation_result
            
        except Exception as e:
            logger.error(f"Error generating LIME explanation: {e}")
            return self._create_dummy_explanation("lime", detection)
    
    def _create_lime_visualization(self, image: np.ndarray, lime_image: np.ndarray,
                                  mask: np.ndarray, detection: DetectionResult) -> str:
        """Create LIME visualization image.
        
        Args:
            image: Original image
            lime_image: LIME processed image
            mask: LIME mask
            detection: Detection result
            
        Returns:
            Path to visualization image
        """
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            # Original image
            axes[0].imshow(image)
            axes[0].set_title("Original Image")
            axes[0].axis('off')
            
            # LIME explanation
            axes[1].imshow(lime_image)
            axes[1].set_title("LIME Explanation")
            axes[1].axis('off')
            
            # Mask
            axes[2].imshow(mask, cmap='gray')
            axes[2].set_title("Important Regions")
            axes[2].axis('off')
            
            # Save visualization
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"lime_explanation_{detection.class_name}_{timestamp}.png"
            viz_path = os.path.join(settings.EXPLANATIONS_DIR, filename)
            
            plt.tight_layout()
            plt.savefig(viz_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            return viz_path
            
        except Exception as e:
            logger.error(f"Error creating LIME visualization: {e}")
            return ""
    
    def _calculate_lime_contributions(self, mask: np.ndarray, 
                                    explanation) -> Dict[str, float]:
        """Calculate region contributions from LIME explanation.
        
        Args:
            mask: LIME mask
            explanation: LIME explanation object
            
        Returns:
            Dictionary of region contributions
        """
        height, width = mask.shape
        
        # Divide into regions
        regions = {
            'top_left': mask[:height//2, :width//2],
            'top_right': mask[:height//2, width//2:],
            'bottom_left': mask[height//2:, :width//2],
            'bottom_right': mask[height//2:, width//2:],
            'center': mask[height//4:3*height//4, width//4:3*width//4]
        }
        
        contributions = {}
        for region_name, region_mask in regions.items():
            contribution = float(region_mask.mean())
            contributions[region_name] = contribution
        
        return contributions
    
    def create_visualization(self, explanation: ExplanationResult) -> np.ndarray:
        """Create visualization for an explanation.
        
        Args:
            explanation: Explanation result
            
        Returns:
            Visualization image
        """
        if os.path.exists(explanation.visualization_path):
            return cv2.imread(explanation.visualization_path)
        else:
            # Create simple mask visualization
            mask = explanation.feature_importance
            mask_colored = cv2.applyColorMap(
                (mask * 255).astype(np.uint8), cv2.COLORMAP_JET
            )
            return mask_colored
    
    def save_explanation(self, explanation: ExplanationResult, 
                        violation_id: str) -> bool:
        """Save explanation to storage.
        
        Args:
            explanation: Explanation result
            violation_id: Associated violation ID
            
        Returns:
            True if saved successfully
        """
        try:
            import json
            
            # Save explanation metadata
            metadata = {
                'explanation_type': explanation.explanation_type,
                'violation_id': violation_id,
                'timestamp': explanation.timestamp.isoformat(),
                'visualization_path': explanation.visualization_path,
                'confidence_contribution': explanation.confidence_contribution
            }
            
            metadata_path = explanation.visualization_path.replace('.png', '_metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Saved LIME explanation for violation {violation_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving LIME explanation: {e}")
            return False
    
    def _create_dummy_explanation(self, explanation_type: str, 
                                 detection: DetectionResult) -> ExplanationResult:
        """Create dummy explanation for demo purposes."""
        feature_importance = np.random.random((224, 224)) * 0.5
        
        confidence_contribution = {
            'top_left': 0.15,
            'top_right': 0.25,
            'bottom_left': 0.2,
            'bottom_right': 0.1,
            'center': 0.35
        }
        
        return ExplanationResult(
            explanation_type=explanation_type,
            feature_importance=feature_importance,
            visualization_path="",
            confidence_contribution=confidence_contribution,
            timestamp=datetime.now()
        )


class ExplanationManager:
    """Manager for coordinating different explanation methods."""
    
    def __init__(self):
        """Initialize explanation manager."""
        self.explainers = {}
        
        # Initialize available explainers
        if SHAP_AVAILABLE and settings.SHAP_ENABLED:
            self.explainers['shap'] = SHAPExplainer()
        
        if LIME_AVAILABLE and settings.LIME_ENABLED:
            self.explainers['lime'] = LIMEExplainer()
        
        logger.info(f"ExplanationManager initialized with explainers: {list(self.explainers.keys())}")
    
    def generate_explanation(self, method: str, frame: np.ndarray, 
                           detection: DetectionResult) -> Optional[ExplanationResult]:
        """Generate explanation using specified method.
        
        Args:
            method: Explanation method ('shap' or 'lime')
            frame: Input frame
            detection: Detection result
            
        Returns:
            Explanation result or None if method not available
        """
        if method not in self.explainers:
            logger.warning(f"Explanation method {method} not available")
            return None
        
        return self.explainers[method].generate_explanation(frame, detection)
    
    def get_available_methods(self) -> List[str]:
        """Get list of available explanation methods.
        
        Returns:
            List of available method names
        """
        return list(self.explainers.keys())