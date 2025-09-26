"""
Fairness analysis module for evaluating detection across vehicle types and conditions.
"""
import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from datetime import datetime
from collections import defaultdict
import json

from src.models.data_models import ViolationEvent, DetectionResult
from src.services.database import DatabaseManager


logger = logging.getLogger(__name__)


class FairnessAnalyzer:
    """Analyzes fairness and bias in violation detection across different groups."""
    
    def __init__(self, database_manager: DatabaseManager = None):
        """Initialize fairness analyzer.
        
        Args:
            database_manager: Database manager for retrieving data
        """
        self.database_manager = database_manager
        self.analysis_history = []
        
        # Define protected attributes for fairness analysis
        self.protected_attributes = {
            'vehicle_type': ['car', 'truck', 'bus', 'motorcycle'],
            'time_of_day': ['morning', 'afternoon', 'evening', 'night'],
            'weather_condition': ['clear', 'rain', 'fog', 'snow'],
            'camera_location': []  # Will be populated from data
        }
        
        logger.info("FairnessAnalyzer initialized")
    
    def analyze_detection_fairness(self, detections: List[DetectionResult], 
                                 violations: List[ViolationEvent]) -> Dict[str, Any]:
        """Analyze fairness in detection across vehicle types and conditions.
        
        Args:
            detections: All detections
            violations: Detected violations
            
        Returns:
            Dictionary with fairness analysis results
        """
        analysis = {
            'analysis_timestamp': datetime.now(),
            'total_detections': len(detections),
            'total_violations': len(violations),
            'fairness_metrics': {},
            'bias_indicators': {}
        }
        
        # Group detections by vehicle type
        detections_by_type = self._group_by_attribute(detections, 'class_name')
        violations_by_type = self._group_violations_by_vehicle_type(violations)
        
        # Calculate detection rates by vehicle type
        detection_rates = {}
        violation_rates = {}
        
        for vehicle_type in self.protected_attributes['vehicle_type']:
            det_count = len(detections_by_type.get(vehicle_type, []))
            viol_count = len(violations_by_type.get(vehicle_type, []))
            
            detection_rates[vehicle_type] = det_count
            violation_rates[vehicle_type] = viol_count / det_count if det_count > 0 else 0
        
        analysis['detection_rates_by_type'] = detection_rates
        analysis['violation_rates_by_type'] = violation_rates
        
        # Calculate fairness metrics
        analysis['fairness_metrics'] = self._calculate_fairness_metrics(
            detection_rates, violation_rates
        )
        
        # Detect bias indicators
        analysis['bias_indicators'] = self._detect_bias_indicators(
            detection_rates, violation_rates
        )
        
        return analysis
    
    def analyze_temporal_fairness(self, violations: List[ViolationEvent]) -> Dict[str, Any]:
        """Analyze fairness across different time periods.
        
        Args:
            violations: List of violations to analyze
            
        Returns:
            Dictionary with temporal fairness analysis
        """
        analysis = {
            'analysis_timestamp': datetime.now(),
            'temporal_distribution': {},
            'hourly_patterns': {},
            'daily_patterns': {}
        }
        
        # Group violations by time of day
        hourly_counts = defaultdict(int)
        daily_counts = defaultdict(int)
        
        for violation in violations:
            hour = violation.timestamp.hour
            day = violation.timestamp.strftime('%A')
            
            hourly_counts[hour] += 1
            daily_counts[day] += 1
        
        analysis['hourly_patterns'] = dict(hourly_counts)
        analysis['daily_patterns'] = dict(daily_counts)
        
        # Calculate time-based fairness metrics
        analysis['temporal_fairness'] = self._calculate_temporal_fairness(
            hourly_counts, daily_counts
        )
        
        return analysis
    
    def analyze_camera_fairness(self, violations: List[ViolationEvent]) -> Dict[str, Any]:
        """Analyze fairness across different camera locations.
        
        Args:
            violations: List of violations to analyze
            
        Returns:
            Dictionary with camera-based fairness analysis
        """
        analysis = {
            'analysis_timestamp': datetime.now(),
            'violations_by_camera': {},
            'camera_fairness_metrics': {}
        }
        
        # Group violations by camera
        camera_violations = defaultdict(list)
        for violation in violations:
            camera_violations[violation.camera_id].append(violation)
        
        analysis['violations_by_camera'] = {
            camera_id: len(viols) for camera_id, viols in camera_violations.items()
        }
        
        # Calculate camera fairness metrics
        if len(camera_violations) > 1:
            analysis['camera_fairness_metrics'] = self._calculate_camera_fairness(
                camera_violations
            )
        
        return analysis
    
    def calculate_demographic_parity(self, group_rates: Dict[str, float]) -> Dict[str, Any]:
        """Calculate demographic parity metrics.
        
        Args:
            group_rates: Violation rates by group
            
        Returns:
            Dictionary with demographic parity analysis
        """
        if not group_rates or len(group_rates) < 2:
            return {'demographic_parity': 1.0, 'analysis': 'Insufficient groups for analysis'}
        
        rates = list(group_rates.values())
        mean_rate = np.mean(rates)
        
        # Calculate parity as 1 - (max_deviation / mean_rate)
        max_deviation = max(abs(rate - mean_rate) for rate in rates)
        parity_score = 1.0 - (max_deviation / mean_rate) if mean_rate > 0 else 1.0
        
        return {
            'demographic_parity': parity_score,
            'mean_rate': mean_rate,
            'rate_range': (min(rates), max(rates)),
            'max_deviation': max_deviation,
            'group_rates': group_rates
        }
    
    def calculate_equalized_odds(self, true_positive_rates: Dict[str, float],
                               false_positive_rates: Dict[str, float]) -> Dict[str, Any]:
        """Calculate equalized odds metrics.
        
        Args:
            true_positive_rates: TPR by group
            false_positive_rates: FPR by group
            
        Returns:
            Dictionary with equalized odds analysis
        """
        if not true_positive_rates or not false_positive_rates:
            return {'equalized_odds': 1.0, 'analysis': 'Insufficient data for analysis'}
        
        # Calculate TPR equality
        tpr_values = list(true_positive_rates.values())
        tpr_parity = 1.0 - (np.std(tpr_values) / np.mean(tpr_values)) if np.mean(tpr_values) > 0 else 1.0
        
        # Calculate FPR equality
        fpr_values = list(false_positive_rates.values())
        fpr_parity = 1.0 - (np.std(fpr_values) / np.mean(fpr_values)) if np.mean(fpr_values) > 0 else 1.0
        
        # Overall equalized odds score
        equalized_odds_score = (tpr_parity + fpr_parity) / 2
        
        return {
            'equalized_odds': equalized_odds_score,
            'tpr_parity': tpr_parity,
            'fpr_parity': fpr_parity,
            'true_positive_rates': true_positive_rates,
            'false_positive_rates': false_positive_rates
        }
    
    def _group_by_attribute(self, detections: List[DetectionResult], 
                           attribute: str) -> Dict[str, List[DetectionResult]]:
        """Group detections by a specific attribute."""
        groups = defaultdict(list)
        for detection in detections:
            attr_value = getattr(detection, attribute, 'unknown')
            groups[attr_value].append(detection)
        return dict(groups)
    
    def _group_violations_by_vehicle_type(self, violations: List[ViolationEvent]) -> Dict[str, List[ViolationEvent]]:
        """Group violations by vehicle type."""
        groups = defaultdict(list)
        for violation in violations:
            vehicle_type = violation.vehicle_detection.class_name
            groups[vehicle_type].append(violation)
        return dict(groups)
    
    def _calculate_fairness_metrics(self, detection_rates: Dict[str, int], 
                                  violation_rates: Dict[str, float]) -> Dict[str, Any]:
        """Calculate comprehensive fairness metrics."""
        metrics = {}
        
        # Demographic parity for detection rates
        if detection_rates:
            total_detections = sum(detection_rates.values())
            detection_proportions = {
                vtype: count / total_detections if total_detections > 0 else 0
                for vtype, count in detection_rates.items()
            }
            metrics['detection_demographic_parity'] = self.calculate_demographic_parity(
                detection_proportions
            )
        
        # Demographic parity for violation rates
        if violation_rates:
            metrics['violation_demographic_parity'] = self.calculate_demographic_parity(
                violation_rates
            )
        
        # Statistical parity difference
        if len(violation_rates) >= 2:
            rates = list(violation_rates.values())
            metrics['statistical_parity_difference'] = max(rates) - min(rates)
        
        return metrics
    
    def _detect_bias_indicators(self, detection_rates: Dict[str, int], 
                              violation_rates: Dict[str, float]) -> Dict[str, Any]:
        """Detect potential bias indicators."""
        indicators = {
            'potential_bias_detected': False,
            'bias_sources': [],
            'recommendations': []
        }
        
        # Check for disproportionate violation rates
        if violation_rates:
            rates = list(violation_rates.values())
            if len(rates) >= 2:
                rate_ratio = max(rates) / min(rates) if min(rates) > 0 else float('inf')
                
                if rate_ratio > 2.0:  # Threshold for significant disparity
                    indicators['potential_bias_detected'] = True
                    indicators['bias_sources'].append('disproportionate_violation_rates')
                    indicators['recommendations'].append(
                        'Review violation detection logic for potential bias against specific vehicle types'
                    )
        
        # Check for detection imbalances
        if detection_rates:
            total_detections = sum(detection_rates.values())
            for vtype, count in detection_rates.items():
                proportion = count / total_detections if total_detections > 0 else 0
                
                # Flag if any vehicle type is severely underrepresented
                if proportion < 0.05 and count > 0:  # Less than 5% but present
                    indicators['potential_bias_detected'] = True
                    indicators['bias_sources'].append(f'underrepresented_{vtype}')
                    indicators['recommendations'].append(
                        f'Consider collecting more data for {vtype} vehicles'
                    )
        
        return indicators
    
    def _calculate_temporal_fairness(self, hourly_counts: Dict[int, int], 
                                   daily_counts: Dict[str, int]) -> Dict[str, Any]:
        """Calculate temporal fairness metrics."""
        fairness = {}
        
        # Hourly distribution fairness
        if hourly_counts:
            hourly_values = list(hourly_counts.values())
            hourly_cv = np.std(hourly_values) / np.mean(hourly_values) if np.mean(hourly_values) > 0 else 0
            fairness['hourly_coefficient_variation'] = hourly_cv
            fairness['hourly_fairness_score'] = max(0, 1 - hourly_cv)
        
        # Daily distribution fairness
        if daily_counts:
            daily_values = list(daily_counts.values())
            daily_cv = np.std(daily_values) / np.mean(daily_values) if np.mean(daily_values) > 0 else 0
            fairness['daily_coefficient_variation'] = daily_cv
            fairness['daily_fairness_score'] = max(0, 1 - daily_cv)
        
        return fairness
    
    def _calculate_camera_fairness(self, camera_violations: Dict[str, List[ViolationEvent]]) -> Dict[str, Any]:
        """Calculate fairness metrics across cameras."""
        fairness = {}
        
        # Violation counts by camera
        violation_counts = {camera_id: len(viols) for camera_id, viols in camera_violations.items()}
        
        # Calculate coefficient of variation
        counts = list(violation_counts.values())
        if counts:
            cv = np.std(counts) / np.mean(counts) if np.mean(counts) > 0 else 0
            fairness['camera_coefficient_variation'] = cv
            fairness['camera_fairness_score'] = max(0, 1 - cv)
            fairness['violation_counts_by_camera'] = violation_counts
        
        return fairness
    
    def generate_fairness_report(self, detections: List[DetectionResult], 
                               violations: List[ViolationEvent]) -> Dict[str, Any]:
        """Generate comprehensive fairness report.
        
        Args:
            detections: All detections
            violations: All violations
            
        Returns:
            Dictionary with complete fairness analysis
        """
        report = {
            'report_timestamp': datetime.now(),
            'data_summary': {
                'total_detections': len(detections),
                'total_violations': len(violations),
                'analysis_period': 'current_session'
            }
        }
        
        # Detection fairness analysis
        report['detection_fairness'] = self.analyze_detection_fairness(detections, violations)
        
        # Temporal fairness analysis
        report['temporal_fairness'] = self.analyze_temporal_fairness(violations)
        
        # Camera fairness analysis
        report['camera_fairness'] = self.analyze_camera_fairness(violations)
        
        # Overall fairness score
        report['overall_fairness_score'] = self._calculate_overall_fairness_score(report)
        
        # Recommendations
        report['recommendations'] = self._generate_fairness_recommendations(report)
        
        # Save to history
        self.analysis_history.append(report)
        
        logger.info("Generated comprehensive fairness report")
        return report
    
    def _calculate_overall_fairness_score(self, report: Dict[str, Any]) -> float:
        """Calculate overall fairness score from all analyses."""
        scores = []
        
        # Detection fairness scores
        det_fairness = report.get('detection_fairness', {}).get('fairness_metrics', {})
        if 'violation_demographic_parity' in det_fairness:
            scores.append(det_fairness['violation_demographic_parity'].get('demographic_parity', 0))
        
        # Temporal fairness scores
        temp_fairness = report.get('temporal_fairness', {}).get('temporal_fairness', {})
        if 'hourly_fairness_score' in temp_fairness:
            scores.append(temp_fairness['hourly_fairness_score'])
        if 'daily_fairness_score' in temp_fairness:
            scores.append(temp_fairness['daily_fairness_score'])
        
        # Camera fairness scores
        cam_fairness = report.get('camera_fairness', {}).get('camera_fairness_metrics', {})
        if 'camera_fairness_score' in cam_fairness:
            scores.append(cam_fairness['camera_fairness_score'])
        
        return np.mean(scores) if scores else 0.0
    
    def _generate_fairness_recommendations(self, report: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on fairness analysis."""
        recommendations = []
        
        overall_score = report.get('overall_fairness_score', 1.0)
        
        if overall_score < 0.7:
            recommendations.append("Overall fairness score is low. Consider reviewing detection algorithms for bias.")
        
        # Check detection fairness
        det_fairness = report.get('detection_fairness', {})
        bias_indicators = det_fairness.get('bias_indicators', {})
        if bias_indicators.get('potential_bias_detected'):
            recommendations.extend(bias_indicators.get('recommendations', []))
        
        # Check temporal patterns
        temp_fairness = report.get('temporal_fairness', {}).get('temporal_fairness', {})
        if temp_fairness.get('hourly_fairness_score', 1.0) < 0.5:
            recommendations.append("Significant hourly variation detected. Consider time-based model adjustments.")
        
        # Check camera fairness
        cam_fairness = report.get('camera_fairness', {}).get('camera_fairness_metrics', {})
        if cam_fairness.get('camera_fairness_score', 1.0) < 0.5:
            recommendations.append("Significant variation across cameras. Consider camera-specific calibration.")
        
        if not recommendations:
            recommendations.append("Fairness analysis shows good performance across all evaluated dimensions.")
        
        return recommendations