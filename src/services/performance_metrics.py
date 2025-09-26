"""
Performance metrics collection and analysis for traffic violation detection system.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import json

from src.models.data_models import ViolationEvent, DetectionResult
from src.services.database import DatabaseManager


logger = logging.getLogger(__name__)


class PerformanceMetrics:
    """Class for tracking accuracy, precision, recall, and F1 scores."""
    
    def __init__(self, database_manager: DatabaseManager = None):
        """Initialize performance metrics collector.
        
        Args:
            database_manager: Database manager for storing metrics
        """
        self.database_manager = database_manager
        self.metrics_history = []
        self.baseline_metrics = {}
        
        # Current period metrics
        self.current_metrics = {
            'total_detections': 0,
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'violation_counts': defaultdict(int),
            'confidence_scores': [],
            'processing_times': []
        }
        
        logger.info("PerformanceMetrics initialized")
    
    def update_detection_metrics(self, detections: List[DetectionResult], 
                               ground_truth: List[DetectionResult] = None):
        """Update detection performance metrics.
        
        Args:
            detections: Model detections
            ground_truth: Ground truth detections (if available)
        """
        self.current_metrics['total_detections'] += len(detections)
        
        # Collect confidence scores
        for detection in detections:
            self.current_metrics['confidence_scores'].append(detection.confidence)
        
        # If ground truth is available, calculate precision/recall
        if ground_truth is not None:
            tp, fp, fn = self._calculate_detection_matches(detections, ground_truth)
            self.current_metrics['true_positives'] += tp
            self.current_metrics['false_positives'] += fp
            self.current_metrics['false_negatives'] += fn
    
    def update_violation_metrics(self, violations: List[ViolationEvent]):
        """Update violation detection metrics.
        
        Args:
            violations: Detected violations
        """
        for violation in violations:
            self.current_metrics['violation_counts'][violation.violation_type] += 1
    
    def update_processing_time(self, processing_time: float):
        """Update processing time metrics.
        
        Args:
            processing_time: Processing time in seconds
        """
        self.current_metrics['processing_times'].append(processing_time)
    
    def calculate_current_metrics(self) -> Dict[str, float]:
        """Calculate current performance metrics.
        
        Returns:
            Dictionary with calculated metrics
        """
        metrics = {}
        
        # Detection metrics
        tp = self.current_metrics['true_positives']
        fp = self.current_metrics['false_positives']
        fn = self.current_metrics['false_negatives']
        
        # Precision, Recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics.update({
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'accuracy': tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        })
        
        # Confidence statistics
        if self.current_metrics['confidence_scores']:
            confidences = self.current_metrics['confidence_scores']
            metrics.update({
                'avg_confidence': np.mean(confidences),
                'min_confidence': np.min(confidences),
                'max_confidence': np.max(confidences),
                'confidence_std': np.std(confidences)
            })
        
        # Processing time statistics
        if self.current_metrics['processing_times']:
            times = self.current_metrics['processing_times']
            metrics.update({
                'avg_processing_time': np.mean(times),
                'min_processing_time': np.min(times),
                'max_processing_time': np.max(times),
                'processing_time_std': np.std(times)
            })
        
        # Violation statistics
        total_violations = sum(self.current_metrics['violation_counts'].values())
        metrics['total_violations'] = total_violations
        metrics['violation_breakdown'] = dict(self.current_metrics['violation_counts'])
        
        return metrics
    
    def _calculate_detection_matches(self, detections: List[DetectionResult], 
                                   ground_truth: List[DetectionResult], 
                                   iou_threshold: float = 0.5) -> Tuple[int, int, int]:
        """Calculate detection matches using IoU threshold.
        
        Args:
            detections: Model detections
            ground_truth: Ground truth detections
            iou_threshold: IoU threshold for matching
            
        Returns:
            Tuple of (true_positives, false_positives, false_negatives)
        """
        if not ground_truth:
            return 0, len(detections), 0
        
        if not detections:
            return 0, 0, len(ground_truth)
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(detections), len(ground_truth)))
        for i, det in enumerate(detections):
            for j, gt in enumerate(ground_truth):
                iou_matrix[i, j] = self._calculate_iou(det.bbox, gt.bbox)
        
        # Find matches using greedy assignment
        matched_gt = set()
        matched_det = set()
        
        # Sort by IoU (highest first)
        matches = []
        for i in range(len(detections)):
            for j in range(len(ground_truth)):
                if iou_matrix[i, j] >= iou_threshold:
                    matches.append((i, j, iou_matrix[i, j]))
        
        matches.sort(key=lambda x: x[2], reverse=True)
        
        # Assign matches
        for det_idx, gt_idx, iou in matches:
            if det_idx not in matched_det and gt_idx not in matched_gt:
                matched_det.add(det_idx)
                matched_gt.add(gt_idx)
        
        true_positives = len(matched_det)
        false_positives = len(detections) - len(matched_det)
        false_negatives = len(ground_truth) - len(matched_gt)
        
        return true_positives, false_positives, false_negatives
    
    def _calculate_iou(self, bbox1: Tuple[int, int, int, int], 
                      bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate IoU between two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def save_metrics_snapshot(self, period_name: str = None) -> bool:
        """Save current metrics as a snapshot.
        
        Args:
            period_name: Name for this evaluation period
            
        Returns:
            True if saved successfully
        """
        try:
            metrics = self.calculate_current_metrics()
            
            if period_name is None:
                period_name = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            snapshot = {
                'period_name': period_name,
                'timestamp': datetime.now(),
                'metrics': metrics,
                'raw_data': {
                    'total_detections': self.current_metrics['total_detections'],
                    'true_positives': self.current_metrics['true_positives'],
                    'false_positives': self.current_metrics['false_positives'],
                    'false_negatives': self.current_metrics['false_negatives']
                }
            }
            
            self.metrics_history.append(snapshot)
            
            # Save to database if available
            if self.database_manager:
                for metric_name, metric_value in metrics.items():
                    if isinstance(metric_value, (int, float)):
                        self.database_manager.save_performance_metric(
                            metric_type=metric_name,
                            metric_value=float(metric_value),
                            evaluation_period=period_name,
                            metadata={'snapshot_timestamp': snapshot['timestamp'].isoformat()}
                        )
            
            logger.info(f"Saved metrics snapshot for period: {period_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving metrics snapshot: {e}")
            return False
    
    def reset_current_metrics(self):
        """Reset current metrics for new evaluation period."""
        self.current_metrics = {
            'total_detections': 0,
            'true_positives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'violation_counts': defaultdict(int),
            'confidence_scores': [],
            'processing_times': []
        }
        logger.info("Reset current metrics")
    
    def set_baseline_metrics(self, metrics: Dict[str, float]):
        """Set baseline metrics for drift detection.
        
        Args:
            metrics: Baseline metrics dictionary
        """
        self.baseline_metrics = metrics.copy()
        logger.info("Set baseline metrics for drift detection")
    
    def detect_drift(self, threshold: float = 0.1) -> Dict[str, Any]:
        """Detect model drift by comparing current metrics to baseline.
        
        Args:
            threshold: Drift threshold (relative change)
            
        Returns:
            Dictionary with drift analysis results
        """
        if not self.baseline_metrics:
            return {'drift_detected': False, 'message': 'No baseline metrics set'}
        
        current_metrics = self.calculate_current_metrics()
        drift_results = {
            'drift_detected': False,
            'drifted_metrics': [],
            'metric_changes': {},
            'analysis_timestamp': datetime.now()
        }
        
        for metric_name, baseline_value in self.baseline_metrics.items():
            if metric_name in current_metrics:
                current_value = current_metrics[metric_name]
                
                if baseline_value != 0:
                    relative_change = abs(current_value - baseline_value) / abs(baseline_value)
                    drift_results['metric_changes'][metric_name] = {
                        'baseline': baseline_value,
                        'current': current_value,
                        'relative_change': relative_change,
                        'absolute_change': current_value - baseline_value
                    }
                    
                    if relative_change > threshold:
                        drift_results['drift_detected'] = True
                        drift_results['drifted_metrics'].append(metric_name)
        
        if drift_results['drift_detected']:
            logger.warning(f"Model drift detected in metrics: {drift_results['drifted_metrics']}")
        
        return drift_results
    
    def get_metrics_trend(self, metric_name: str, periods: int = 10) -> List[Dict[str, Any]]:
        """Get trend for a specific metric over recent periods.
        
        Args:
            metric_name: Name of metric to analyze
            periods: Number of recent periods to include
            
        Returns:
            List of metric values over time
        """
        trend_data = []
        
        # Get recent snapshots
        recent_snapshots = self.metrics_history[-periods:] if len(self.metrics_history) >= periods else self.metrics_history
        
        for snapshot in recent_snapshots:
            if metric_name in snapshot['metrics']:
                trend_data.append({
                    'timestamp': snapshot['timestamp'],
                    'period_name': snapshot['period_name'],
                    'value': snapshot['metrics'][metric_name]
                })
        
        return trend_data
    
    def generate_performance_summary(self) -> Dict[str, Any]:
        """Generate comprehensive performance summary.
        
        Returns:
            Dictionary with performance summary
        """
        current_metrics = self.calculate_current_metrics()
        
        summary = {
            'current_metrics': current_metrics,
            'metrics_history_count': len(self.metrics_history),
            'baseline_set': bool(self.baseline_metrics),
            'summary_timestamp': datetime.now()
        }
        
        # Add drift analysis if baseline is set
        if self.baseline_metrics:
            summary['drift_analysis'] = self.detect_drift()
        
        # Add trends for key metrics
        key_metrics = ['precision', 'recall', 'f1_score', 'avg_confidence']
        summary['trends'] = {}
        for metric in key_metrics:
            if metric in current_metrics:
                summary['trends'][metric] = self.get_metrics_trend(metric, periods=5)
        
        return summary